#include "src/models/qwen/model_config.hpp"

#include <algorithm>
#include <string>

#include "src/core/gguf_config_schema.hpp"

namespace gufo::models::qwen {

bool HasMtpTensors(const core::GgufReader& reader) noexcept {
  return std::ranges::any_of(reader.GetTensors(), [](const auto& t) {
    return t.name.starts_with("mtp.") ||
           t.name.find(".mtp.") != std::string_view::npos ||
           t.name.find(".nextn.") != std::string_view::npos;
  });
}

bool HasVisionTensors(const core::GgufReader& reader) noexcept {
  return std::ranges::any_of(reader.GetTensors(), [](const auto& t) {
    return t.name.starts_with("model.visual") ||
           t.name.starts_with("visual.") || t.name.starts_with("v.");
  });
}

std::optional<ModelConfig> ExtractModelConfig(const core::GgufReader& reader,
                                              std::string* error_msg) try {
  ModelConfig config;

  namespace cfg = gufo::config;
  namespace gg = cfg::gguf;
  gg::Reader general(reader, "general");
  config.architecture =
      general.Has("architecture") ? general.String("architecture") : "qwen";
  if (general.Has("name"))
    config.model_name = general.String("name");
  gg::Reader r(reader, config.architecture);
  r.Decoder(
      {config.hidden_size, config.context_length, config.num_attention_heads,
       config.num_key_value_heads, config.full_attention_interval,
       config.ssm_conv_kernel, config.ssm_state_size, config.ssm_group_count,
       config.ssm_time_step_rank, config.ssm_inner_size},
      false);
  r.Read({{cfg::intermediate_size, &config.intermediate_size},
          {cfg::rope_theta, &config.rope_theta}},
         false);
  config.head_dim = r.Optional(cfg::head_dim,
                               config.hidden_size / config.num_attention_heads);
  cfg::CheckAttention(config.num_attention_heads, config.num_key_value_heads,
                      config.head_dim);
  if (!r.Has(cfg::head_dim) && config.hidden_size % config.num_attention_heads)
    throw std::runtime_error("cannot infer integral attention head dimension");
  config.rotary_dim = r.Optional(gg::rotary_dim, config.head_dim);
  if (r.Optional(gg::value_dim, config.head_dim) != config.head_dim)
    throw std::runtime_error("attention key/value dimensions differ");
  if (r.Has(cfg::rms_norm_eps) && r.Float(cfg::rms_norm_eps) != 1e-6F)
    throw std::runtime_error("unsupported layer norm epsilon");
  if (r.Has(gg::rope_sections)) {
    const auto sections = r.Array(gg::rope_sections);
    if (sections.size() != 4 || sections[3] != 0 ||
        std::ranges::any_of(
            sections, [&](auto n) { return n > config.rotary_dim / 2; }) ||
        sections[0] + sections[1] + sections[2] != config.rotary_dim / 2)
      throw std::runtime_error("invalid rope dimension sections");
  }

  const auto total_layers =
      r.Optional(cfg::num_hidden_layers, config.num_layers);
  const auto layers_in_block_count = r.Optional(gg::mtp, 0U);
  config.mtp_num_layers =
      r.Has(gg::mtp) ? layers_in_block_count : HasMtpTensors(reader);
  if (layers_in_block_count > total_layers)
    throw std::runtime_error("MTP layer count exceeds qwen block count");
  config.num_layers = total_layers - layers_in_block_count;

  r.RecurrentLayers(total_layers, config.Decoder());
  r.CheckKeys();

  if (HasVisionTensors(reader))
    throw std::runtime_error(
        "Model contains vision encoder tensors; text-only contract violation");
  if (const auto* token_embd = reader.FindTensor("token_embd.weight");
      token_embd != nullptr) {
    const auto elements = token_embd->ElementCount();
    if (elements % config.hidden_size ||
        elements / config.hidden_size > UINT32_MAX)
      throw std::runtime_error("invalid token embedding vocabulary dimension");
    config.vocab_size =
        static_cast<std::uint32_t>(elements / config.hidden_size);
  }

  if (!config.IsValidQwen())
    throw std::runtime_error(
        "Model config failed Qwen structural validation (head_dim=" +
        std::to_string(config.head_dim) +
        ", layers=" + std::to_string(config.num_layers) + ")");
  return config;
} catch (const std::runtime_error& e) {
  if (error_msg)
    *error_msg = e.what();
  return std::nullopt;
}

bool RequiresPinnedChatTemplate(const core::GgufReader& reader) {
  const auto config = ExtractModelConfig(reader);
  return config.has_value() && config->num_layers == 64 &&
         config->hidden_size == 5120 && config->vocab_size == 248320;
}

}  // namespace gufo::models::qwen
