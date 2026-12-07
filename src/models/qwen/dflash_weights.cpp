#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/core/gguf_config_schema.hpp"
#include "src/models/qwen/dflash_config.hpp"

namespace gufo::speculative {
namespace {

models::QwenTensorRef TensorRef(const core::GgufReader& reader,
                                std::string_view name) {
  const auto* tensor = reader.FindTensor(name);
  if (tensor == nullptr || tensor->data == nullptr) {
    return {};
  }

  const auto tensor_address = reinterpret_cast<std::uintptr_t>(tensor->data);
  std::size_t available_bytes = 0;
  for (const auto& region : reader.GetMappedRegions()) {
    const auto region_address = reinterpret_cast<std::uintptr_t>(region.data);
    if (tensor_address < region_address) {
      continue;
    }
    const auto offset = tensor_address - region_address;
    if (offset < region.size) {
      available_bytes = region.size - offset;
      break;
    }
  }
  return {.data = tensor->data,
          .type = tensor->type,
          .num_elements = tensor->ElementCount(),
          .available_bytes = available_bytes};
}

void SetError(std::string* error_msg, std::string message) {
  if (error_msg != nullptr) {
    *error_msg = std::move(message);
  }
}

[[nodiscard]] bool IsSupportedMatrixType(core::GgmlType type) noexcept {
  return type == core::GgmlType::kF32 || type == core::GgmlType::kBF16 ||
         type == core::GgmlType::kQ8_0 || type == core::GgmlType::kQ4_K ||
         type == core::GgmlType::kQ6_K;
}

[[nodiscard]] bool IsSupportedVectorType(core::GgmlType type) noexcept {
  return type == core::GgmlType::kF32 || type == core::GgmlType::kBF16;
}

[[nodiscard]] bool BindRequiredTensor(const core::GgufReader& reader,
                                      std::string_view name,
                                      std::size_t expected_elements,
                                      bool matrix,
                                      models::QwenTensorRef& destination,
                                      std::string* error_msg) {
  destination = TensorRef(reader, name);
  if (destination.empty()) {
    SetError(error_msg, "DFlash-2 GGUF is missing required tensor '" +
                            std::string(name) + "'");
    return false;
  }
  if (destination.num_elements != expected_elements) {
    SetError(error_msg, "DFlash-2 tensor '" + std::string(name) + "' has " +
                            std::to_string(destination.num_elements) +
                            " elements; expected " +
                            std::to_string(expected_elements));
    return false;
  }
  const bool supported = matrix ? IsSupportedMatrixType(destination.type)
                                : IsSupportedVectorType(destination.type);
  if (!supported) {
    SetError(error_msg, "DFlash-2 tensor '" + std::string(name) +
                            "' has unsupported type " +
                            std::string(core::ToString(destination.type)));
    return false;
  }
  if (!destination.FitsAvailableStorage()) {
    SetError(error_msg, "DFlash-2 tensor '" + std::string(name) +
                            "' exceeds its mapped GGUF storage");
    return false;
  }
  return true;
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
  std::uint32_t section_dim = 0;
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

  const std::size_t hidden = config.hidden_size;
  const std::size_t intermediate = config.intermediate_size;
  const std::size_t attention = config.AttentionSize();
  const std::size_t kv =
      static_cast<std::size_t>(config.num_key_value_heads) * config.head_dim;
  const std::size_t groups = hidden / df_cfg.conv_group_size;
  const std::size_t dynamic_coefficients =
      std::size_t{2} * df_cfg.conv_kernel_size * groups;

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
  weights.selector_predecessor =
      TensorRef(reader, "selector_predecessor.weight");
  if (!IsSupportedMatrixType(weights.selector_predecessor.type) ||
      !weights.selector_predecessor.FitsAvailableStorage()) {
    SetError(error_msg,
             "DFlash-2 selector_predecessor.weight has unsupported storage");
    return std::nullopt;
  }
  const std::size_t inferred_vocab =
      weights.selector_predecessor.num_elements / df_cfg.selector_rank;
  if (inferred_vocab == 0 || !std::in_range<std::uint32_t>(inferred_vocab)) {
    SetError(error_msg, "DFlash-2 selector vocabulary size is invalid");
    return std::nullopt;
  }
  config.vocab_size = static_cast<std::uint32_t>(inferred_vocab);
  if (df_cfg.mask_token_id >= config.vocab_size)
    throw std::runtime_error("DFlash-2 mask token exceeds the vocabulary");

  if (!BindRequiredTensor(reader, "selector_successor.weight",
                          inferred_vocab * df_cfg.selector_rank, true,
                          weights.selector_successor, error_msg) ||
      !BindRequiredTensor(reader, "selector_hidden.weight",
                          hidden * df_cfg.selector_rank, true,
                          weights.selector_hidden, error_msg)) {
    return std::nullopt;
  }

  const std::size_t encoder_input = df_cfg.target_layer_ids.size() * hidden;
  if (!BindRequiredTensor(reader, "fc.weight", hidden * encoder_input, true,
                          weights.fc_projection, error_msg) ||
      !BindRequiredTensor(reader, "enc.output_norm.weight", hidden, false,
                          weights.fc_norm, error_msg) ||
      !BindRequiredTensor(reader, "output_norm.weight", hidden, false,
                          weights.output_norm, error_msg)) {
    return std::nullopt;
  }
  const auto fc_scale = TensorRef(reader, "fc.scale");
  if (!fc_scale.empty() &&
      (fc_scale.num_elements != 1 || !IsSupportedVectorType(fc_scale.type) ||
       !fc_scale.FitsAvailableStorage() || fc_scale.Get(0) != 1.0F)) {
    SetError(error_msg,
             "DFlash-2 fc.scale must be absent or a unit F32/BF16 scalar");
    return std::nullopt;
  }

  weights.layers.resize(df_cfg.num_layers);
  for (std::uint32_t i = 0; i < df_cfg.num_layers; ++i) {
    const std::string layer_prefix = "blk." + std::to_string(i) + ".";
    auto& layer = weights.layers[i];
    auto& transformer = layer.transformer;
    transformer.is_full_attention = true;

    if (!BindRequiredTensor(reader, layer_prefix + "attn_norm.weight", hidden,
                            false, transformer.attn_norm, error_msg) ||
        !BindRequiredTensor(reader, layer_prefix + "attn_q.weight",
                            attention * hidden, true, transformer.attn_q,
                            error_msg) ||
        !BindRequiredTensor(reader, layer_prefix + "attn_k.weight", kv * hidden,
                            true, transformer.attn_k, error_msg) ||
        !BindRequiredTensor(reader, layer_prefix + "attn_v.weight", kv * hidden,
                            true, transformer.attn_v, error_msg) ||
        !BindRequiredTensor(reader, layer_prefix + "attn_output.weight",
                            hidden * attention, true, transformer.attn_output,
                            error_msg) ||
        !BindRequiredTensor(reader, layer_prefix + "attn_q_norm.weight",
                            config.head_dim, false, transformer.attn_q_norm,
                            error_msg) ||
        !BindRequiredTensor(reader, layer_prefix + "attn_k_norm.weight",
                            config.head_dim, false, transformer.attn_k_norm,
                            error_msg) ||
        !BindRequiredTensor(reader, layer_prefix + "ffn_norm.weight", hidden,
                            false, transformer.ffn_norm, error_msg) ||
        !BindRequiredTensor(reader, layer_prefix + "ffn_gate.weight",
                            intermediate * hidden, true, transformer.ffn_gate,
                            error_msg) ||
        !BindRequiredTensor(reader, layer_prefix + "ffn_up.weight",
                            intermediate * hidden, true, transformer.ffn_up,
                            error_msg) ||
        !BindRequiredTensor(reader, layer_prefix + "ffn_down.weight",
                            hidden * intermediate, true, transformer.ffn_down,
                            error_msg) ||
        !BindRequiredTensor(reader, layer_prefix + "attn_conv_base",
                            hidden * df_cfg.conv_kernel_size * 2U, false,
                            layer.attention_conv_base, error_msg) ||
        !BindRequiredTensor(reader, layer_prefix + "attn_conv_proj.weight",
                            dynamic_coefficients * hidden, true,
                            layer.attention_conv_projection, error_msg) ||
        !BindRequiredTensor(reader, layer_prefix + "ffn_conv_base",
                            hidden * df_cfg.conv_kernel_size * 2U, false,
                            layer.ffn_conv_base, error_msg) ||
        !BindRequiredTensor(reader, layer_prefix + "ffn_conv_proj.weight",
                            dynamic_coefficients * hidden, true,
                            layer.ffn_conv_projection, error_msg)) {
      return std::nullopt;
    }
  }

  return weights;
} catch (const std::exception& e) {
  SetError(error_msg, e.what());
  return std::nullopt;
}

}  // namespace gufo::speculative
