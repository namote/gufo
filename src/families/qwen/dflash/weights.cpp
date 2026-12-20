#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/core/gguf_config_schema.hpp"
#include "src/families/qwen/dflash/config.hpp"
#include "src/families/qwen/dflash/weight_map.hpp"

namespace gufo::speculative {
namespace {

void SetError(std::string* error_msg, std::string message) {
  if (error_msg != nullptr) {
    *error_msg = std::move(message);
  }
}

}  // namespace

std::optional<QwenDFlashWeights> QwenDFlashWeights::LoadFromGguf(
    const core::GgufReader& reader, std::string* error_msg) try {
  const auto architecture = reader.GetMetadataString("general.architecture");
  if (!architecture.has_value() || *architecture != "dflash") {
    SetError(error_msg, "DFlash-2 GGUF requires general.architecture='dflash'");
    return std::nullopt;
  }

  namespace gg = config::gguf;
  gg::Reader schema(reader, *architecture);
  QwenDFlashWeights weights;
  auto& config = weights.config;
  auto& df_cfg = weights.dflash_config;
  ReadDraftDimensions(weights, schema, schema);
  config.rope_theta = schema.Float(gufo::config::rope_theta);
  const auto has_sections = schema.Has(gg::rope_sections);
  // With neither a partial dimension nor sections, plain RoPE rotates
  // the full head, as in a checkpoint with no partial_rotary_factor.
  std::uint32_t section_dim = config.head_dim;
  if (has_sections) {
    const auto sections = schema.Array(gg::rope_sections);
    if (sections.size() != 4 || !sections[0] || sections[0] > UINT32_MAX / 2 ||
        sections[1] || sections[2] || sections[3])
      throw std::runtime_error(
          "DFlash-2 GGUF requires degenerate four-section M-RoPE");
    section_dim = static_cast<std::uint32_t>(sections[0] * 2);
  }
  config.rotary_dim = schema.Optional(gg::rotary_dim, section_dim);
  if (has_sections && config.rotary_dim != section_dim)
    throw std::runtime_error(
        "DFlash-2 GGUF rotary dimension disagrees with M-RoPE sections");
  ValidateDraftRotary(config);
  df_cfg.mask_token_id =
      gg::Reader(reader, "tokenizer.ggml").UInt({"mask_token_id", 0});
  df_cfg.causal = schema.Boolean("attention.causal");
  if (schema.Optional(gg::value_dim, config.head_dim) != config.head_dim ||
      std::abs(schema.Optional(gufo::config::rms_norm_eps, 1e-6F) - 1e-6F) >
          1e-9F ||
      schema.Optional({"logit_scale", 0}, 1.F) != 1.F)
    throw std::runtime_error(
        "unsupported DFlash-2 attention geometry or scaling");
  if (schema.Has(gg::sliding_pattern)) {
    const auto pattern = schema.Array(gg::sliding_pattern);
    if (pattern.size() != config.num_layers ||
        std::ranges::any_of(pattern, [](auto v) { return v != 1; }))
      throw std::runtime_error(
          "DFlash-2 requires sliding attention on every layer");
  }
  // GGUF numbers layer inputs; the drafter taps the previous layer's output.
  const auto encoded_target_layers = schema.Array(gg::target_layers);
  schema.CheckKeys();
  if (encoded_target_layers.empty()) {
    SetError(error_msg, "DFlash-2 target layer list must not be empty");
    return std::nullopt;
  }
  df_cfg.target_layer_ids.reserve(encoded_target_layers.size());
  for (const std::uint64_t encoded_layer : encoded_target_layers) {
    if (encoded_layer == 0 ||
        !std::in_range<std::uint32_t>(encoded_layer - 1U)) {
      SetError(error_msg,
               "DFlash-2 target layer indices must use positive GGUF "
               "layer-input numbering");
      return std::nullopt;
    }
    const auto normalized = static_cast<std::uint32_t>(encoded_layer - 1U);
    if (!df_cfg.target_layer_ids.empty() &&
        normalized <= df_cfg.target_layer_ids.back()) {
      SetError(error_msg,
               "DFlash-2 target layer indices must be strictly increasing");
      return std::nullopt;
    }
    df_cfg.target_layer_ids.push_back(normalized);
  }

  // DFlash-2 uses the target model's embedding and output head. Private copies
  // are accepted but not required.
  if (reader.FindTensor("d2t") != nullptr) {
    SetError(error_msg,
             "DFlash-2 reduced-vocabulary d2t exports are not supported yet");
    return std::nullopt;
  }

  const auto* predecessor_tensor =
      reader.FindTensor("selector_predecessor.weight");
  if (predecessor_tensor == nullptr || predecessor_tensor->data == nullptr ||
      predecessor_tensor->ElementCount() % df_cfg.selector_rank != 0) {
    SetError(error_msg,
             "DFlash-2 selector_predecessor.weight has invalid dimensions");
    return std::nullopt;
  }
  const std::size_t inferred_vocab =
      predecessor_tensor->ElementCount() / df_cfg.selector_rank;
  if (inferred_vocab == 0 || !std::in_range<std::uint32_t>(inferred_vocab)) {
    SetError(error_msg, "DFlash-2 selector vocabulary size is invalid");
    return std::nullopt;
  }
  config.vocab_size = static_cast<std::uint32_t>(inferred_vocab);
  if (df_cfg.mask_token_id >= config.vocab_size)
    throw std::runtime_error("DFlash-2 mask token exceeds the vocabulary");

  using namespace core::weights;
  BindDraftWeights(
      weights, true,
      [&](TensorRef& ref, const std::string& name,
          std::initializer_list<std::size_t> shape, UploadRole role) {
        std::size_t elements = 1;
        for (const auto dim : shape) {
          if (!dim || elements > SIZE_MAX / dim)
            throw std::runtime_error("invalid weight dimensions: " + name);
          elements *= dim;
        }
        const std::vector<std::uint64_t> dims(std::rbegin(shape),
                                              std::rend(shape));
        ref = FindGgufTensor(reader, name, dims);
        RequireTensor(ref, name, role, elements,
                      shape.size() == 2 ? dims.front() : 0);
      });
  const auto fc_scale = FindGgufTensor(reader, "fc.scale");
  if (!fc_scale.empty() &&
      (fc_scale.num_elements != 1 ||
       !UploadAccepts(UploadRole::kFloatOrBf16, fc_scale.type) ||
       !fc_scale.FitsAvailableStorage() || fc_scale.Get(0) != 1.0F)) {
    SetError(error_msg,
             "DFlash-2 fc.scale must be absent or a unit F32/BF16 scalar");
    return std::nullopt;
  }

  return weights;
} catch (const std::exception& e) {
  SetError(error_msg, e.what());
  return std::nullopt;
}

}  // namespace gufo::speculative
