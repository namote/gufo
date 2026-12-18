#ifndef GUFO_MODELS_MISTRAL5_WEIGHT_MAP_HPP_
#define GUFO_MODELS_MISTRAL5_WEIGHT_MAP_HPP_

#include <cstdint>
#include <string>
#include <vector>

#include "src/core/weights/safetensors_index.hpp"
#include "src/models/mistral5/config.hpp"

namespace gufo::models::mistral5 {

/// Logical weights. Mixer* and Ffn* belong to a block (or MTP module),
/// Vision* to a vision layer or the vision tower.
enum class Tensor : std::uint8_t {
  kTokenEmbedding,
  kFinalNorm,
  kOutput,
  kReadout,  ///< Final read over the residual streams.
  // Residual connections of a block: read, write and retention logits.
  kMixerNorm,
  kMixerRead,
  kMixerWrite,
  kMixerRetention,
  kFfnNorm,
  kFfnRead,
  kFfnWrite,
  kFfnRetention,
  // GDP mixer.
  kGdpQ,
  kGdpK,
  kGdpV,
  kGdpGate,
  kGdpDecay,
  kGdpBeta,
  kGdpOut,
  kGdpQConv,
  kGdpKConv,
  kGdpVConv,
  kGdpALog,
  kGdpDtBias,
  kGdpNorm,
  // Sparse MQA and its indexer.
  kAttentionQ,
  kAttentionK,
  kAttentionV,
  kAttentionOut,
  kIndexerQ,
  kIndexerQNorm,
  kIndexerK,
  kIndexerKNorm,
  kIndexerHeadWeights,
  // Dense FFN.
  kDenseUp,
  kDenseDown,
  // Latent shortcut MoE.
  kShortcutNorm,
  kShortcutRead,
  kRouter,
  kRouterBias,
  kLatentDown,
  kLatentNorm,
  kLatentUp,
  kExpertUp,
  kExpertDown,
  kSharedUp,
  kSharedDown,
  // MTP input.
  kMtpInput,
  kMtpNormEmbedding,
  kMtpNormHidden,
  kMtpNorm,
  // Vision tower, projector and adapter.
  kVisionPatch,
  kVisionPreNorm,
  kVisionAttentionNorm,
  kVisionQ,
  kVisionK,
  kVisionV,
  kVisionOut,
  kVisionFfnNorm,
  kVisionGate,
  kVisionDown,
  kVisionUp,
  kVisionMergeNorm,
  kVisionMerge,
  kAdapterIn,
  kAdapterOut,
};

/// Which tensor of a logical weight: the values, a LayerNorm bias, the
/// MXFP8 `qscale_weight` or the MXFP4 per-block `weight_scale`.
enum class Part : std::uint8_t { kWeight, kBias, kQscale, kBlockScale };

enum class Scope : std::uint8_t { kModel, kBlock, kMtp, kVision };

struct TensorSpec {
  Tensor field{};
  Part part{Part::kWeight};
  Scope scope{Scope::kModel};
  std::uint32_t index{};   ///< Block, MTP module or vision layer.
  std::uint32_t expert{};  ///< Routed expert; 0 elsewhere.
  core::weights::ExpectedTensor tensor;
};

/// Every checkpoint tensor of `config` with its name, dtype and shape.
std::vector<TensorSpec> WeightMap(const Config& config);

/// Problems matching WeightMap(config) against `checkpoint`; empty when
/// each tensor is claimed exactly once with its dtype and shape.
std::vector<std::string> CheckWeights(
    const Config& config, const core::weights::IndexedTensors& checkpoint);

}  // namespace gufo::models::mistral5

#endif  // GUFO_MODELS_MISTRAL5_WEIGHT_MAP_HPP_
