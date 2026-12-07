#include "src/models/embedding_gemma2/config.hpp"

#include <charconv>
#include <filesystem>
#include <map>
#include <string>
#include <string_view>

#include "src/core/config_schema.hpp"
#include "src/models/embedding_gemma2/audio_processor.hpp"
#include "src/models/embedding_gemma2/image_processor.hpp"

namespace gufo::models::embedding_gemma2 {
namespace {
namespace cfg = gufo::config;
using cfg::Field;

void ReadTextConfig(const json::Value& value, TextConfig& out) {
  LayerGeometry defaults;
  cfg::Read(value,
            {{cfg::vocab_size, out.vocab_size},
             {cfg::hidden_size, out.hidden_size},
             {Field::Uint("hidden_size_per_layer_input", 1),
              out.hidden_size_per_layer_input},
             {cfg::intermediate_size, out.intermediate_size},
             {cfg::num_hidden_layers, out.num_hidden_layers},
             {cfg::num_attention_heads, out.num_attention_heads},
             {Field::Uint("embedding_dim", 1), out.embedding_dim},
             {cfg::sliding_window, out.sliding_window},
             {cfg::rms_norm_eps, out.rms_norm_eps},
             {cfg::head_dim, defaults.head_dim},
             {cfg::num_key_value_heads, defaults.num_key_value_heads}},
            {"layer_types",
             "per_layer_config",
             "rope_parameters",
             {"attention_bias", false},
             {"attention_dropout", 0},
             "hidden_activation",
             {cfg::max_position_embeddings, 262144}},
            true);
  // Each layer inherits the geometry of its named attention type.
  std::map<std::string_view, LayerGeometry> types;
  for (const auto& [key, parameters] :
       cfg::Member(value, "rope_parameters").require_object()) {
    auto layer = defaults;
    if (key == "full_attention")
      layer.type = LayerType::kFullAttention;
    else if (key != "sliding_attention")
      throw std::runtime_error("unknown attention type " + key);
    if (!cfg::Matches(parameters, {{"rope_type", "default"}},
                      {{cfg::rope_theta, layer.rope_theta}}))
      throw std::runtime_error("unsupported rotary configuration");
    types.emplace(key, layer);
  }
  const auto& layers = cfg::Member(value, "layer_types").require_array();
  if (layers.size() != out.num_hidden_layers)
    throw std::runtime_error("expected an attention type per layer");
  for (const auto& layer : layers)
    out.layers.push_back(types.at(layer.require_string()));
  if (const auto* overrides = value.find("per_layer_config"))
    for (const auto& [key, dimensions] : overrides->require_object()) {
      std::uint32_t index;
      const auto* end = key.data() + key.size();
      const auto parsed = std::from_chars(key.data(), end, index);
      if (parsed.ec != std::errc{} || parsed.ptr != end)
        throw std::runtime_error("invalid layer index " + key);
      auto& layer = out.layers.at(index);
      cfg::Read(dimensions,
                {{cfg::head_dim, layer.head_dim},
                 {cfg::num_key_value_heads, layer.num_key_value_heads}});
    }
}

ModelConfig Decode(const json::Value& root) {
  ModelConfig config;
  config.model_type = cfg::Member(root, "model_type").require_string();
  config.dtype = cfg::Member(root, "dtype").require_string();
  const auto& architectures =
      cfg::Member(root, "architectures").require_array();
  if (!architectures.empty())
    config.architecture = architectures.front().require_string();
  const auto& text = cfg::Member(root, "text_config");
  config.text_model_type = cfg::Member(text, "model_type").require_string();
  config.hidden_activation =
      cfg::Member(text, "hidden_activation").require_string();
  ReadTextConfig(text, config.text);
  cfg::Object fields(root);
  auto has_tokens =
      [&](std::initializer_list<std::pair<const char*, std::uint32_t>>
              expected) {
        bool supported = true;
        for (const auto& [key, id] : expected)
          supported &= fields.Optional(Field::Uint(
                           key, 0, config.text.vocab_size - 1)) == id;
        return supported;
      };
  const bool image_tokens = has_tokens({{"boi_token_id", 255999},
                                        {"image_token_id", kImageTokenId},
                                        {"eoi_token_id", 258882}});
  const bool audio_tokens = has_tokens({{"boa_token_id", 256000},
                                        {"audio_token_id", kAudioTokenId},
                                        {"eoa_token_index", 258883}});
  fields.Optional(Field::Uint("video_token_id", 0, config.text.vocab_size - 1));
  const auto image_length =
      fields.Optional(Field::Uint("vision_soft_tokens_per_image", 1));
  fields.CheckKeys({"text_config", "audio_config", "vision_config"}, true);
  if (const auto* vision = root.find("vision_config")) {
    const auto* rope = vision->find("rope_parameters");
    config.supported_vision =
        cfg::Matches(*vision,
                     {{"model_type", "gemma4_vision"},
                      {"dtype", "bfloat16"},
                      {"hidden_activation", "gelu_pytorch_tanh"},
                      {cfg::hidden_size, 768},
                      {cfg::intermediate_size, 3072},
                      {cfg::num_hidden_layers, 16},
                      {cfg::num_attention_heads, 12},
                      {cfg::num_key_value_heads, 12},
                      {cfg::head_dim, 64},
                      {"patch_size", 16},
                      {"pooling_kernel_size", 3},
                      {"position_embedding_size", 10240},
                      {"standardize", false},
                      {"use_clipped_linears", false},
                      {"attention_bias", false},
                      {cfg::rms_norm_eps, 1e-6}},
                     {"rope_parameters",
                      {"attention_dropout", 0},
                      {"default_output_length", 280},
                      {"global_head_dim", 64},
                      {cfg::max_position_embeddings, 131072}},
                     true);
    const bool supported_rope =
        rope &&
        cfg::Matches(*rope, {{"rope_type", "axial"}, {cfg::rope_theta, 100}});
    config.supported_vision &=
        supported_rope && image_tokens && image_length == 280;
  }
  if (const auto* audio = root.find("audio_config")) {
    config.supported_audio =
        cfg::Matches(*audio,
                     {{"model_type", "gemma4_audio"},
                      {"dtype", "bfloat16"},
                      {"hidden_act", "silu"},
                      {cfg::hidden_size, 1024},
                      {cfg::num_hidden_layers, 12},
                      {cfg::num_attention_heads, 8},
                      {"output_proj_dims", 1536},
                      {"conv_kernel_size", 5},
                      {"attention_chunk_size", 12},
                      {"attention_context_left", 13},
                      {"attention_context_right", 0},
                      {"attention_invalid_logits_value", -1e9},
                      {"attention_logit_cap", 50},
                      {"gradient_clipping", 1e10},
                      {"residual_weight", 0.5},
                      {cfg::rms_norm_eps, 1e-6},
                      {"use_clipped_linears", true},
                      {"subsampling_conv_channels", {128, 32}}},
                     {}, true) &&
        audio_tokens;
  }
  return config;
}

template<class Check>
bool ValidateProcessor(const std::string& model_dir, const char* component,
                       Check check, std::string* error) {
  const auto path = std::filesystem::path(model_dir) / "processor_config.json";
  auto supported = cfg::LoadDocument(path, [&](const json::Value& root) {
    cfg::Read(root, {},
              {{"processor_class", "EmbeddingGemma2Processor"},
               {"audio_ms_per_token", 40},
               {"audio_seq_length", 280},
               {"image_seq_length", 280},
               "feature_extractor",
               "image_processor",
               "video_processor"});
    return check(cfg::Member(root, component));
  });
  if (!supported.value_or(false) && error)
    *error =
        std::string("embedding_gemma2: unsupported or missing ") + component;
  return supported.value_or(false);
}

}  // namespace

bool ValidateImageProcessor(const std::string& model_dir, std::string* error) {
  return ValidateProcessor(
      model_dir, "image_processor",
      [](const auto& obj) {
        return cfg::Matches(obj,
                            {{"image_processor_type", "Gemma4ImageProcessor"},
                             {"do_convert_rgb", true},
                             {"do_resize", true},
                             {"do_rescale", true},
                             {"do_normalize", false},
                             {"patch_size", 16},
                             {"pooling_kernel_size", 3},
                             {"max_soft_tokens", 280},
                             {"resample", 3}},
                            {"rescale_factor",
                             {"image_seq_length", 280},
                             "image_mean",
                             "image_std"}) &&
               std::abs(cfg::Number(obj, Field::Real("rescale_factor")) -
                        1.0 / 255.0) < 1e-15;
      },
      error);
}

bool ValidateAudioProcessor(const std::string& model_dir, std::string* error) {
  return ValidateProcessor(
      model_dir, "feature_extractor",
      [](const auto& obj) {
        return cfg::Matches(
            obj, {{"feature_extractor_type", "Gemma4AudioFeatureExtractor"},
                  {"sampling_rate", int(kAudioSampleRate)},
                  {"feature_size", int(kAudioMelBins)},
                  {"frame_length", int(kAudioFrame)},
                  {"hop_length", int(kAudioHop)},
                  {"fft_length", int(kAudioFft)},
                  {"min_frequency", 0},
                  {"max_frequency", 8000},
                  {"mel_floor", 0.001},
                  {"dither", 0},
                  {"preemphasis", 0},
                  {"input_scale_factor", 1},
                  {"padding_value", 0},
                  {"padding_side", "right"},
                  {"fft_overdrive", false},
                  {"preemphasis_htk_flavor", true},
                  {"return_attention_mask", true},
                  {"per_bin_mean", nullptr},
                  {"per_bin_stddev", nullptr}});
      },
      error);
}

std::optional<ModelConfig> ParseModelConfig(const std::string& json_contents) {
  return cfg::ParseDocument(json_contents, Decode);
}

std::optional<ModelConfig> LoadModelConfigFromPath(
    const std::string& model_dir) {
  return cfg::LoadDocument(std::filesystem::path(model_dir) / "config.json",
                           Decode);
}

bool IsSupportedModelConfig(const ModelConfig& config) {
  const TextConfig& text = config.text;
  if (config.model_type != "embedding_gemma2" ||
      config.architecture != "EmbeddingGemma2Model" ||
      config.text_model_type != "embedding_gemma2_text" ||
      config.dtype != "bfloat16" ||
      config.hidden_activation != "gelu_pytorch_tanh" ||
      text.vocab_size != 262144 || text.hidden_size != 512 ||
      text.hidden_size_per_layer_input != 512 ||
      text.intermediate_size != 2048 || text.num_hidden_layers != 24 ||
      text.num_attention_heads != 4 || text.embedding_dim != 768 ||
      text.sliding_window != 512 || text.layers.size() != 24) {
    return false;
  }
  for (const LayerGeometry& layer : text.layers) {
    const bool full = layer.type == LayerType::kFullAttention;
    if (layer.head_dim != (full ? 512U : 256U) ||
        layer.num_key_value_heads != (full ? 1U : 2U) ||
        layer.rope_theta != (full ? 1000000.0F : 10000.0F)) {
      return false;
    }
  }
  return true;
}

}  // namespace gufo::models::embedding_gemma2
