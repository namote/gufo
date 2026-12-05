#ifndef GUFO_MODELS_QWEN_ADAPTATION_HPP_
#define GUFO_MODELS_QWEN_ADAPTATION_HPP_

// The Qwen3.5/3.8 dense (27B) AdaptationSchema: every matrix a LoRA can name,
// in llama.cpp GGUF tensor names and Hugging Face PEFT module paths, with the
// routes that carry a runtime hook marked adaptable.

#include <cstdint>
#include <memory>
#include <span>

#include "src/core/adapt/schema.hpp"
#include "src/models/qwen/model_config.hpp"
#include "src/models/qwen/state.hpp"

namespace gufo::models::qwen {

/// Roles the 27B runtime adds a LoRA delta after (src/models/qwen/hip/lora.*):
/// the output head (also the DFlash drafter's, which shares it), attention
/// q/k/v/o, the Gated DeltaNet projections (qkv, z, alpha, beta, out) and the
/// dense FFN, on GGUF and EXL3 weights alike. Other roles are refused at load.
[[nodiscard]] bool LoraHooked(adapt::MatrixRole role) noexcept;

/// Whether layer `layer` of `config` is a full-attention layer (else Gated
/// DeltaNet), as the weight loader decides.
[[nodiscard]] constexpr bool IsFullAttentionLayer(
    const ModelConfig& config, std::uint32_t layer) noexcept {
  return config.full_attention_interval != 0 &&
         (layer + 1) % config.full_attention_interval == 0;
}

/// The schema of a loaded configuration. Its architecture is
/// `config.architecture` (a llama.cpp LoRA's general.architecture must
/// match it).
[[nodiscard]] std::shared_ptr<const adapt::AdaptationSchema>
AdaptationSchemaFor(const ModelConfig& config);

/// The packed sign vector of the prism-rotated input group matrix `id`
/// reads in `weights` (QwenLayerRotation: attn_in for the attention and
/// DeltaNet input projections, attn_out_in, ssm_out_in, ffn_in for gate/up,
/// ffn_down_in), or null for a plain input. The head always reads plain
/// rows (the runtime norms them again for a rotated head).
[[nodiscard]] const std::uint32_t* LoraInputSigns(
    const QwenModelWeights& weights, adapt::MatrixId id) noexcept;

/// Folds a rotated input group into LoRA A ([rank][in], in place): each row
/// a becomes H·D·a, so A' (H·D·x) = A x (as the loader folds ssm_alpha and
/// ssm_beta). `in` must be a multiple of 128; false otherwise.
[[nodiscard]] bool FoldLoraInputRotation(std::span<float> a, std::uint32_t rank,
                                         std::uint32_t in,
                                         const std::uint32_t* signs);

}  // namespace gufo::models::qwen

#endif  // GUFO_MODELS_QWEN_ADAPTATION_HPP_
