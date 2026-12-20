#ifndef GUFO_FAMILIES_QWEN_DFLASH_WEIGHTS_HPP_
#define GUFO_FAMILIES_QWEN_DFLASH_WEIGHTS_HPP_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/weights/tensor_ref.hpp"
#include "src/families/qwen/tokenizer.hpp"

namespace gufo::speculative {

/// Configuration for a DFlash-2 block-diffusion drafting model.
struct QwenDFlashConfig {
  /// Zero-based target layer outputs from which hidden representations are
  /// extracted.
  std::vector<std::uint32_t> target_layer_ids;

  /// Total diffusion block size, including the committed anchor token.
  std::uint32_t block_size{0};

  /// Diffusion mask token ID.
  tokenization::TokenId mask_token_id{0};

  /// Dynamic causal-convolution kernel width and channel grouping.
  std::uint32_t conv_kernel_size{0};
  std::uint32_t conv_group_size{0};

  /// Low-rank candidate selector topology.
  std::uint32_t selector_rank{0};
  std::uint32_t selector_top_k{0};

  /// Attention topology: the injected window, and inside the current block
  /// either every block key (non-causal, the Qwen3.8 27B drafter) or keys up
  /// to the query (causal, the Qwen4 35B-A3B drafter).
  std::uint32_t sliding_window{0};
  bool causal{false};

  /// Number of transformer blocks in the draft model.
  std::uint32_t num_layers{0};
};

struct DFlashDecoderConfig {
  std::uint32_t hidden_size{}, intermediate_size{}, vocab_size{};
  std::uint32_t generation_vocab_size{};
  std::uint32_t num_attention_heads{}, num_key_value_heads{}, head_dim{},
      rotary_dim{};
  std::uint32_t context_length{}, num_layers{};
  float rope_theta{};

  [[nodiscard]] std::uint32_t AttentionSize() const noexcept {
    return num_attention_heads * head_dim;
  }
  [[nodiscard]] std::uint32_t GenerationVocabSize() const noexcept {
    return generation_vocab_size ? generation_vocab_size : vocab_size;
  }
};

/// DFlash-2 transformer weights plus the layer-local dynamic convolutions.
struct QwenDFlashLayerWeights {
  struct {
    core::weights::TensorRef attn_norm, ffn_norm;
    core::weights::TensorRef attn_q, attn_k, attn_v, attn_output;
    core::weights::TensorRef attn_q_norm, attn_k_norm;
    core::weights::TensorRef ffn_gate, ffn_up, ffn_down;
  } transformer;

  /// [hidden_size, conv_kernel_size, 2]
  core::weights::TensorRef attention_conv_base;
  core::weights::TensorRef ffn_conv_base;

  /// [hidden_size, 2 * conv_kernel_size * (hidden_size / conv_group_size)]
  core::weights::TensorRef attention_conv_projection;
  core::weights::TensorRef ffn_conv_projection;
};

/// Immutable weights for DFlash-2 models.
struct QwenDFlashWeights {
  speculative::DFlashDecoderConfig config;
  QwenDFlashConfig dflash_config;

  /// Only plain RoPE with a sliding window on every layer is supported.
  /// Translating every Q/K position together preserves relative rotations.
  /// A target with validated context extension may therefore advance the
  /// window farther, provided the entire window and block fit natively.
  [[nodiscard]] std::uint32_t ContextCapacity(
      std::uint32_t extended_target_context) const noexcept {
    const auto native = config.context_length;
    const auto& d = dflash_config;
    if (extended_target_context > native && d.block_size >= 2 &&
        d.sliding_window >= d.block_size && d.sliding_window <= native &&
        d.block_size <= native - d.sliding_window)
      return extended_target_context;
    return native;
  }

  // Feature fusion encoder: compresses multi-layer target hidden states
  core::weights::TensorRef
      fc_projection;  // [n_target_layers * hidden_size, draft_hidden_size]
  core::weights::TensorRef fc_norm;  // [draft_hidden_size] RMSNorm

  // Shared / tied target embeddings and LM head
  core::weights::TensorRef token_embedding;
  core::weights::TensorRef output_norm;
  core::weights::TensorRef output;
  /// The target's head_in rotation signs when `output` is a rotated target
  /// head (device pointer once bound to a GPU target), else null. The draft
  /// rotates its normed rows before `output` and after `selector_hidden`.
  const std::uint32_t* output_rotation = nullptr;

  // Draft transformer decoder layers and layer-local dynamic convolutions.
  std::vector<QwenDFlashLayerWeights> layers;

  // DFlash-2 low-rank candidate path selector.
  core::weights::TensorRef selector_predecessor;  // [selector_rank, vocab_size]
  core::weights::TensorRef selector_successor;    // [selector_rank, vocab_size]
  core::weights::TensorRef selector_hidden;  // [hidden_size, selector_rank]

  /// Keeps the host storage the tensor references point into (a mapped
  /// safetensors file); null for GGUF weights, whose reader the owner keeps.
  std::shared_ptr<const void> storage;

  [[nodiscard]] static std::optional<QwenDFlashWeights> LoadFromGguf(
      const core::GgufReader& reader, std::string* error_msg = nullptr);

  /// Loads a Hugging Face DFlash-2 checkpoint: `path` is its directory, or
  /// its model.safetensors with config.json beside it. Reads the topology
  /// from config.json (dflash_config.target_layer_ids are layer outputs,
  /// used as they are) and maps the tensors; F32/BF16 storage only.
  [[nodiscard]] static std::optional<QwenDFlashWeights> LoadFromSafetensors(
      const std::filesystem::path& path, std::string* error_msg = nullptr);

  /// Whether `path` names a Hugging Face checkpoint (a directory or a
  /// .safetensors file) rather than a GGUF file.
};

}  // namespace gufo::speculative

#endif  // GUFO_FAMILIES_QWEN_DFLASH_WEIGHTS_HPP_
