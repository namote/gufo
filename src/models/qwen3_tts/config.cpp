#include "src/models/qwen3_tts/config.hpp"

#include "src/core/config_schema.hpp"

namespace gufo::models::qwen3_tts {
namespace {
namespace cfg = gufo::config;
using cfg::Field;

constexpr auto groups = Field::Uint("num_code_groups", 1);
constexpr auto codebook_dim = Field::Uint("codebook_dim", 1);
constexpr auto codebook_size = Field::Uint("codebook_size", 1);
constexpr auto quantizers = Field::Uint("num_quantizers", 1);
constexpr auto semantic_quantizers = Field::Uint("num_semantic_quantizers", 1);
constexpr auto layer_scale = Field::Real("layer_scale_initial_scale", 0);

void ReadRates(const json::Value& object, const char* name,
               std::vector<std::uint32_t>& target) {
  if (const auto* array = object.find(name)) {
    target = cfg::UIntArray(*array, Field::Uint(name, 1));
    if (target.empty())
      throw std::runtime_error(std::string("empty rates array ") + name);
  }
}

void ReadTalker(const json::Value& object, TalkerConfig& out) {
  cfg::ReadDecoder(object, out,
                   {{Field::Uint("text_vocab_size", 1), out.text_vocab_size},
                    {Field::Uint("text_hidden_size", 1), out.text_hidden_size},
                    {Field::Uint("codec_eos_token_id"), out.codec_eos_token_id},
                    {Field::Uint("codec_bos_id"), out.codec_bos_id},
                    {Field::Uint("codec_pad_id"), out.codec_pad_id},
                    {Field::Uint("codec_think_id"), out.codec_think_id},
                    {Field::Uint("codec_nothink_id"), out.codec_nothink_id},
                    {Field::Uint("codec_think_bos_id"), out.codec_think_bos_id},
                    {Field::Uint("codec_think_eos_id"), out.codec_think_eos_id},
                    {groups, out.num_code_groups}},
                   {{"attention_bias", false},
                    {"attention_dropout", 0},
                    "codec_language_id",
                    "code_predictor_config",
                    {"hidden_act", "silu"},
                    {"position_id_per_seconds", 13},
                    "rope_scaling",
                    {cfg::sliding_window.name, nullptr},
                    "spk_id",
                    "spk_is_dialect",
                    {"use_sliding_window", false}});
  for (const auto& [name, dest] :
       {std::pair{"spk_id", &out.spk_id},
        {"codec_language_id", &out.codec_language_id}})
    if (const auto* values = object.find(name))
      for (const auto& [key, value] : values->require_object())
        dest->emplace(key,
                      static_cast<std::uint32_t>(cfg::CheckedNumber(
                          value, Field::Uint(name, 0, out.vocab_size - 1))));
  if (const auto* dialects = object.find("spk_is_dialect"))
    for (const auto& [key, value] : dialects->require_object()) {
      if (value.is_bool() && !value.as_bool())
        out.spk_dialect.emplace(key, std::nullopt);
      else
        out.spk_dialect.emplace(key, value.require_string());
    }
  cfg::ReadRopeScaling(object, out.mrope_section, out.mrope_interleaved,
                       out.head_dim);
}

ModelConfig Decode(const json::Value& root) {
  ModelConfig out;
  cfg::Read(root,
            {{Field::Uint("im_start_token_id"), out.im_start_token_id},
             {Field::Uint("im_end_token_id"), out.im_end_token_id},
             {Field::Uint("tts_pad_token_id"), out.tts_pad_token_id},
             {Field::Uint("tts_bos_token_id"), out.tts_bos_token_id},
             {Field::Uint("tts_eos_token_id"), out.tts_eos_token_id}},
            {{"assistant_token_id", 77091},
             "tokenizer_type",
             "tts_model_size",
             "tts_model_type",
             "talker_config",
             "speaker_encoder_config"},
            true);
  out.model_type = cfg::Member(root, "model_type").require_string();
  out.tokenizer_type = cfg::Member(root, "tokenizer_type").require_string();
  out.tts_model_size = cfg::Member(root, "tts_model_size").require_string();
  out.tts_model_type = cfg::Member(root, "tts_model_type").require_string();
  out.variant = ParseModelVariant(out.tts_model_type);
  if (const auto* talker = root.find("talker_config")) {
    ReadTalker(*talker, out.talker);
    if (const auto* predictor = talker->find("code_predictor_config")) {
      cfg::ReadDecoder(*predictor, out.code_predictor,
                       {{groups, out.code_predictor.num_code_groups}},
                       {{"attention_bias", false},
                        {"attention_dropout", 0},
                        {"hidden_act", "silu"},
                        "layer_types",
                        {"max_window_layers", 28},
                        {"rope_scaling", nullptr},
                        {cfg::sliding_window.name, nullptr},
                        {"use_sliding_window", false}});
      if (const auto* types = predictor->find("layer_types")) {
        if (types->require_array().size() !=
                out.code_predictor.num_hidden_layers ||
            !std::ranges::all_of(types->items(), [](const auto& v) {
              return v.require_string() == "full_attention";
            }))
          throw std::runtime_error("unsupported code predictor layer types");
      }
    }
  }
  if (const auto* speaker = root.find("speaker_encoder_config")) {
    auto& parsed = out.speaker_encoder.emplace();
    cfg::Read(*speaker, {{Field::Uint("enc_dim", 1), parsed.embedding_dim},
                         {Field::Uint("sample_rate", 1), parsed.sample_rate}});
  }
  if (out.talker.num_code_groups != out.code_predictor.num_code_groups ||
      out.talker.num_code_groups < 2 ||
      std::max({out.talker.codec_eos_token_id, out.talker.codec_bos_id,
                out.talker.codec_pad_id, out.talker.codec_think_id,
                out.talker.codec_nothink_id, out.talker.codec_think_bos_id,
                out.talker.codec_think_eos_id}) >= out.talker.vocab_size ||
      std::max({out.im_start_token_id, out.im_end_token_id,
                out.tts_pad_token_id, out.tts_bos_token_id,
                out.tts_eos_token_id}) >= out.talker.text_vocab_size)
    throw std::runtime_error(
        "inconsistent codec group or vocabulary dimensions");
  return out;
}

void ReadSpeechTokenizer(const json::Value& root, SpeechTokenizerConfig& out) {
  cfg::Read(
      root,
      {{Field::Uint("input_sample_rate", 1), out.input_sample_rate},
       {Field::Uint("output_sample_rate", 1), out.output_sample_rate},
       {Field::Uint("decode_upsample_rate", 1), out.decode_upsample_rate},
       {Field::Uint("encode_downsample_rate", 1), out.encode_downsample_rate},
       {Field::Uint("encoder_valid_num_quantizers", 1),
        out.encoder_valid_num_quantizers}},
      {"decoder_config", "encoder_config"}, true);
  out.model_type = cfg::Member(root, "model_type").require_string();
  if (const auto* decoder = root.find("decoder_config")) {
    cfg::Read(*decoder,
              {{Field::Uint("latent_dim", 1), out.latent_dim},
               {codebook_dim, out.codebook_dim},
               {codebook_size, out.codebook_size},
               {Field::Uint("decoder_dim", 1), out.decoder_dim},
               {cfg::hidden_size, out.hidden_size},
               {cfg::intermediate_size, out.intermediate_size},
               {cfg::head_dim, out.head_dim},
               {cfg::num_attention_heads, out.num_attention_heads},
               {cfg::num_hidden_layers, out.num_hidden_layers},
               {cfg::num_key_value_heads, out.num_key_value_heads},
               {quantizers, out.num_quantizers},
               {semantic_quantizers, out.num_semantic_quantizers},
               {cfg::sliding_window, out.sliding_window},
               {layer_scale, out.layer_scale_initial_scale},
               {cfg::rms_norm_eps, out.rms_norm_eps},
               {cfg::rope_theta, out.rope_theta}},
              {{"attention_bias", false},
               {"attention_dropout", 0},
               {"hidden_act", "silu"},
               {cfg::max_position_embeddings, 8000},
               {"semantic_codebook_size", 4096},
               "upsample_rates",
               "upsampling_ratios",
               {"vector_quantization_hidden_dimension", 512}},
              true);
    ReadRates(*decoder, "upsample_rates", out.upsample_rates);
    ReadRates(*decoder, "upsampling_ratios", out.upsampling_ratios);
  }
  if (const auto* encoder = root.find("encoder_config")) {
    cfg::Read(
        *encoder,
        {{Field::Uint("audio_channels", 1), out.encoder_audio_channels},
         {codebook_dim, out.encoder_codebook_dim},
         {codebook_size, out.encoder_codebook_size},
         {cfg::hidden_size, out.encoder_hidden_size},
         {cfg::intermediate_size, out.encoder_intermediate_size},
         {cfg::head_dim, out.encoder_head_dim},
         {cfg::num_attention_heads, out.encoder_num_attention_heads},
         {cfg::num_hidden_layers, out.encoder_num_hidden_layers},
         {cfg::num_key_value_heads, out.encoder_num_key_value_heads},
         {quantizers, out.encoder_num_quantizers},
         {semantic_quantizers, out.encoder_num_semantic_quantizers},
         {Field::Uint("num_filters", 1), out.encoder_num_filters},
         {Field::Uint("num_residual_layers", 1),
          out.encoder_num_residual_layers},
         {Field::Uint("kernel_size", 1), out.encoder_kernel_size},
         {Field::Uint("last_kernel_size", 1), out.encoder_last_kernel_size},
         {Field::Uint("residual_kernel_size", 1),
          out.encoder_residual_kernel_size},
         {Field::Uint("compress", 1), out.encoder_compress},
         {Field::Uint("dilation_growth_rate", 1),
          out.encoder_dilation_growth_rate},
         {cfg::sliding_window, out.encoder_sliding_window},
         {layer_scale, out.encoder_layer_scale_initial_scale},
         {Field::Real("norm_eps", std::numeric_limits<float>::denorm_min()),
          out.encoder_norm_eps},
         {cfg::rope_theta, out.encoder_rope_theta}},
        {{"_frame_rate", 12.5},
         {"attention_bias", false},
         {"attention_dropout", 0},
         {"hidden_act", "gelu"},
         {cfg::max_position_embeddings, 8000},
         {"normalize", false},
         {"pad_mode", "constant"},
         {"sampling_rate", 24000},
         {"trim_right_ratio", 1},
         {"upsample_groups", 512},
         "upsampling_ratios",
         {"use_causal_conv", true},
         {"use_conv_shortcut", false},
         {"use_streaming", false},
         {"vector_quantization_hidden_dimension", 256}},
        true);
    ReadRates(*encoder, "upsampling_ratios", out.encoder_upsampling_ratios);
  }
  cfg::CheckAttention(out.num_attention_heads, out.num_key_value_heads,
                      out.head_dim);
  cfg::CheckAttention(out.encoder_num_attention_heads,
                      out.encoder_num_key_value_heads, out.encoder_head_dim);
  if (out.num_semantic_quantizers > out.num_quantizers ||
      out.encoder_num_semantic_quantizers > out.encoder_valid_num_quantizers ||
      out.encoder_valid_num_quantizers > out.encoder_num_quantizers)
    throw std::runtime_error("inconsistent speech tokenizer quantizer counts");
}
}  // namespace

ModelVariant ParseModelVariant(std::string_view model_type) {
  if (model_type == "base") {
    return ModelVariant::kBase;
  }
  if (model_type == "voice_design") {
    return ModelVariant::kVoiceDesign;
  }
  if (model_type == "custom_voice") {
    return ModelVariant::kCustomVoice;
  }
  return ModelVariant::kUnsupported;
}

bool IsSupportedModelConfig(const ModelConfig& config) {
  if (config.model_type != "qwen3_tts" ||
      config.tokenizer_type != "qwen3_tts_tokenizer_12hz" ||
      config.tts_model_size != "1b7" ||
      config.variant == ModelVariant::kUnsupported) {
    return false;
  }
  return config.variant != ModelVariant::kBase ||
         config.speaker_encoder.has_value();
}

std::optional<ModelConfig> ParseModelConfig(const std::string& json_contents) {
  return cfg::ParseDocument(json_contents, Decode);
}

std::optional<ModelConfig> LoadModelConfigFromPath(
    const std::string& model_dir) {
  const std::filesystem::path dir = model_dir;
  auto result = cfg::LoadDocument(dir / "config.json", Decode);
  const auto speech = dir / "speech_tokenizer/config.json";
  std::error_code ec;
  if (result && std::filesystem::exists(speech, ec) &&
      !LoadSpeechTokenizerConfigFromPath(model_dir, &result->speech_tokenizer))
    return std::nullopt;
  if (result &&
      result->speech_tokenizer.num_quantizers != result->talker.num_code_groups)
    return std::nullopt;
  return ec ? std::nullopt : result;
}

bool LoadSpeechTokenizerConfigFromPath(const std::string& model_dir,
                                       SpeechTokenizerConfig* config) {
  if (!config)
    return false;
  const auto path =
      std::filesystem::path(model_dir) / "speech_tokenizer/config.json";
  auto parsed = cfg::LoadDocument(path, [&](const json::Value& root) {
    auto candidate = *config;
    ReadSpeechTokenizer(root, candidate);
    return candidate;
  });
  if (parsed)
    *config = std::move(*parsed);
  return parsed.has_value();
}
}  // namespace gufo::models::qwen3_tts
