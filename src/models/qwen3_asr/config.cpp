#include "src/models/qwen3_asr/config.hpp"

#include "src/core/config_schema.hpp"

namespace gufo::models::qwen3_asr {
namespace {
namespace cfg = gufo::config;
using cfg::Field;

ModelConfig Decode(const json::Value& root) {
  cfg::CheckKeys(root, {"support_languages", "thinker_config"}, true);
  ModelConfig out;
  out.model_type = cfg::Member(root, "model_type").require_string();
  const auto& architectures =
      cfg::Member(root, "architectures").require_array();
  if (!architectures.empty())
    out.architecture = architectures.front().require_string();
  if (const auto* languages = root.find("support_languages"))
    for (const auto& item : languages->require_array())
      out.supported_languages.push_back(item.require_string());
  const auto& thinker = cfg::Member(root, "thinker_config");
  cfg::Read(thinker,
            {{Field::Uint("audio_start_token_id"), out.audio_start_token_id},
             {Field::Uint("audio_end_token_id"), out.audio_end_token_id},
             {Field::Uint("audio_token_id"), out.audio_token_id}},
            {"audio_config", "text_config"}, true);
  out.dtype = cfg::Member(thinker, "dtype").require_string();
  const auto& audio = cfg::Member(thinker, "audio_config");
  cfg::Read(
      audio,
      {{Field::Uint("num_mel_bins", 1), out.audio.num_mel_bins},
       {Field::Uint("d_model", 1), out.audio.d_model},
       {Field::Uint("encoder_layers", 1), out.audio.encoder_layers},
       {Field::Uint("encoder_attention_heads", 1),
        out.audio.encoder_attention_heads},
       {Field::Uint("encoder_ffn_dim", 1), out.audio.encoder_ffn_dim},
       {Field::Uint("max_source_positions", 1), out.audio.max_source_positions},
       {Field::Uint("n_window", 1), out.audio.n_window},
       {Field::Uint("n_window_infer", 1), out.audio.n_window_infer},
       {Field::Uint("conv_chunksize", 1), out.audio.conv_chunksize},
       {Field::Uint("downsample_hidden_size", 1),
        out.audio.downsample_hidden_size},
       {Field::Uint("output_dim", 1), out.audio.output_dim},
       {Field::Real("attention_dropout", 0, 1), out.audio.attention_dropout}},
      {{"activation_dropout", 0},
       {"activation_function", "gelu"},
       {"dropout", 0},
       {cfg::num_hidden_layers, 24},
       {"scale_embedding", false}},
      true);
  const auto& text = cfg::Member(thinker, "text_config");
  cfg::ReadDecoder(text, out.text, {},
                   {{"attention_bias", false},
                    {"attention_dropout", 0},
                    {"hidden_act", "silu"},
                    "rope_scaling"});
  cfg::ReadRopeScaling(text, out.text.mrope_section, out.text.mrope_interleaved,
                       out.text.head_dim);
  return out;
}
}  // namespace

std::optional<ModelConfig> ParseModelConfig(const std::string& json_contents) {
  return cfg::ParseDocument(json_contents, Decode);
}

std::optional<ModelConfig> LoadModelConfigFromPath(
    const std::string& model_dir) {
  return cfg::LoadDocument(std::filesystem::path(model_dir) / "config.json",
                           Decode);
}

bool IsSupportedModelConfig(const ModelConfig& config) {
  const ModelConfig defaults;
  return config.model_type == "qwen3_asr" &&
         config.architecture == "Qwen3ASRForConditionalGeneration" &&
         config.dtype == "bfloat16" && config.audio == defaults.audio &&
         config.text == defaults.text &&
         config.audio_start_token_id == defaults.audio_start_token_id &&
         config.audio_end_token_id == defaults.audio_end_token_id &&
         config.audio_token_id == defaults.audio_token_id;
}

}  // namespace gufo::models::qwen3_asr
