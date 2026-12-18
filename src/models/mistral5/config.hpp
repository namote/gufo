#ifndef GUFO_MODELS_MISTRAL5_CONFIG_HPP_
#define GUFO_MODELS_MISTRAL5_CONFIG_HPP_

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "src/core/json.hpp"
#include "src/families/decoder/definition.hpp"

namespace gufo::models::mistral5 {

using families::decoder::FeedForward;

/// One mixer and the FFN that follows it: a recurrent mixer is GDP, the other
/// sparse MQA; experts are the latent shortcut MoE. `layers.N` in the
/// checkpoint is a sublayer index: the mixer's tensors sit at `mixer_layer`;
/// a dense FFN at its own sublayer; a MoE FFN at the mixer's sublayer (its own
/// is empty).
struct Block {
  families::decoder::LayerKind kind{{true}, FeedForward::None};
  std::uint32_t mixer_layer{};
  std::uint32_t ffn_layer{};  ///< Meaningless without a feed-forward block.
};

/// Sparse MQA token selection (`dsa`). Each attention sublayer computes its
/// own indexer ("full"); "shared" and "off" are rejected.
struct Indexer {
  std::uint32_t top_k{};
  std::uint32_t heads{};
  std::uint32_t head_dim{};
  float norm_eps{};
  bool fp8_keys{};      ///< The reference stores indexer keys in FP8.
  bool fp8_kv_cache{};  ///< The reference stores the MQA KV cache in FP8.
};

struct Attention {
  std::uint32_t heads{};
  std::uint32_t kv_heads{};
  std::uint32_t head_dim{};
  Indexer indexer;
};

/// Gated DeltaNet with `householder` delta steps per token.
struct Gdp {
  std::uint32_t heads{};  ///< Query/key heads equal value heads.
  std::uint32_t qk_head_dim{};
  std::uint32_t v_head_dim{};
  std::uint32_t conv_kernel{};
  std::uint32_t householder{};
};

/// Latent shortcut MoE: sigmoid router with a score-space bias, routed
/// experts on a latent of `latent_dim`, one shared expert.
struct Moe {
  std::uint32_t experts{};
  std::uint32_t experts_per_token{};
  std::uint32_t expert_hidden{};
  std::uint32_t latent_dim{};
  float routed_scale{};
};

struct WideResidual {
  std::uint32_t streams{};
  float max_forget{};
};

/// "MXFP8" linears are BF16 plus an F32 `qscale_weight` per block of 1 row x
/// `block_in` inputs, quantized to e4m3 at load. FFN linears (dense, shared
/// expert, MTP input) carry one whenever the block is present; attention
/// projections and the indexer query projection when their flags are set.
/// Routed experts are packed MXFP4 independently of this block.
struct Quantization {
  std::uint32_t block_in{};
  bool attention_projections{};
  bool indexer_q_projection{};
};

/// One MTP module applied `depth` times; single residual stream.
struct Mtp {
  std::uint32_t layers{};
  std::uint32_t depth{};
  Indexer indexer;
};

struct Vision {
  std::uint32_t hidden{};
  std::uint32_t intermediate{};
  std::uint32_t layers{};
  std::uint32_t heads{};
  std::uint32_t channels{};
  std::uint32_t patch{};
  std::uint32_t image_size{};
  std::uint32_t max_image_size{};
  std::uint32_t merge{};  ///< Patch merger window side.
  float rope_theta{};
  std::uint32_t image_token{};
  std::uint32_t image_break_token{};
  std::uint32_t image_end_token{};
};

/// MXFP4 storage: e2m1 pairs per byte, one E8M0 scale per 32 inputs.
inline constexpr std::uint32_t kMxfp4Block = 32;

/// Architecture of a Mistral 5 params.json. Every key is either bound or
/// listed as accepted and ignored; unknown keys and features this package
/// does not implement throw std::runtime_error.
struct Config {
  std::uint32_t hidden{};
  std::uint32_t sublayers{};  ///< n_layers: characters of the pattern.
  std::uint32_t vocab{};
  std::uint32_t max_positions{};
  std::uint32_t dense_hidden{};  ///< hidden_dim of the dense FFN.
  float norm_eps{};
  float activation_clamp{};  ///< act(x) = max(0, c tanh(x / c))^2.
  bool logits_fp32{};
  std::string pattern;
  std::vector<Block> blocks;
  Attention attention;
  Gdp gdp;
  Moe moe;
  WideResidual residual;
  std::optional<Quantization> quantization;
  std::optional<Mtp> mtp;
  std::optional<Vision> vision;

  static Config Parse(const json::Value& params);

  /// The blocks in order over the wide residual streams.
  [[nodiscard]] families::decoder::Definition Decoder() const;
};

/// The blocks of a hybrid_layer_pattern: M (GDP) or * (attention) mixers,
/// each optionally followed by E (MoE) or - (dense). Throws on any other
/// sequence.
std::vector<Block> ParsePattern(std::string_view pattern);

}  // namespace gufo::models::mistral5

#endif  // GUFO_MODELS_MISTRAL5_CONFIG_HPP_
