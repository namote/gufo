// Hugging Face (safetensors) loader of DFlash-2 drafters. The GGUF loader is
// in dflash_weights.cpp; both fill the same QwenDFlashWeights.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/core/config_schema.hpp"
#include "src/core/json.hpp"
#include "src/core/platform/mapped_file.hpp"
#include "src/core/safetensors_reader.hpp"
#include "src/models/qwen/dflash_config.hpp"

namespace gufo::speculative {
namespace {

void SetError(std::string* error_msg, std::string message) {
  if (error_msg != nullptr)
    *error_msg = std::move(message);
}

/// One F32/BF16 tensor of a mapped model.safetensors.
struct SafetensorsTensor {
  models::QwenTensorRef ref;
  std::vector<std::size_t> shape;
};

/// A mapped model.safetensors and its F32/BF16 tensors by name.
struct SafetensorsFile {
  platform::ReadOnlyMappedFile file;
  std::map<std::string, SafetensorsTensor, std::less<>> tensors;
};

[[nodiscard]] bool ReadSafetensors(const std::filesystem::path& path,
                                   SafetensorsFile& out,
                                   std::string* error_msg) {
  std::string error;
  out.file = platform::ReadOnlyMappedFile::Open(path, &error);
  if (!out.file.valid() || out.file.size() < 8) {
    SetError(error_msg, "cannot map DFlash-2 safetensors " + path.string() +
                            (error.empty() ? "" : ": " + error));
    return false;
  }
  const std::uint8_t* base = out.file.data();
  const std::size_t size = out.file.size();
  core::SafetensorsReader reader;
  try {
    reader = core::SafetensorsReader::Read(base, size, 64U << 20U);
  } catch (const std::exception& e) {
    SetError(error_msg, path.string() + ": " + e.what());
    return false;
  }
  const auto* payload_base = base + reader.payload_offset;
  constexpr auto kInvalid = std::numeric_limits<std::size_t>::max();
  for (const auto& [name, entry] : reader.header.members()) {
    if (name == "__metadata__")
      continue;
    const auto layout = core::SafetensorsReader::Decode(
        entry, [](const auto& v) { return v.as_size(kInvalid); });
    if (!layout) {
      SetError(error_msg, path.string() + ": invalid entry " + name);
      return false;
    }
    const auto elements = layout->Elements();
    if (!elements || !*elements ||
        std::find(layout->shape.begin(), layout->shape.end(), kInvalid) !=
            layout->shape.end()) {
      SetError(error_msg, path.string() + ": invalid shape of " + name);
      return false;
    }
    if (!layout->InBounds(reader.payload_size)) {
      SetError(error_msg, path.string() + ": tensor " + name +
                              " lies outside the payload");
      return false;
    }
    const auto& dtype = layout->dtype;
    core::GgmlType type = core::GgmlType::kF32;
    std::size_t element_bytes = 0;
    if (dtype == "BF16") {
      type = core::GgmlType::kBF16;
      element_bytes = 2;
    } else if (dtype == "F32") {
      element_bytes = 4;
    } else {
      // Other dtypes stay unbound: a required tensor then reports missing.
      continue;
    }
    if (!layout->MatchesBytes(element_bytes)) {
      SetError(error_msg,
               path.string() + ": tensor " + name + " has a wrong byte size");
      return false;
    }
    out.tensors.emplace(
        name,
        SafetensorsTensor{
            .ref =
                {
                    .data = payload_base + layout->begin,
                    .type = type,
                    .num_elements = *elements,
                    .available_bytes = reader.payload_size - layout->begin,
                },
            .shape = {layout->shape.begin(), layout->shape.end()},
        });
  }
  return true;
}

/// Binds `name`, which must have exactly `shape` (Hugging Face order:
/// matrices [out][in]); a transposed tensor of the same size is refused.
[[nodiscard]] bool BindSafetensor(const SafetensorsFile& file,
                                  const std::string& name,
                                  const std::vector<std::size_t>& shape,
                                  models::QwenTensorRef& destination,
                                  std::string* error_msg) {
  const auto it = file.tensors.find(name);
  if (it == file.tensors.end()) {
    SetError(error_msg,
             "DFlash-2 safetensors lacks the F32/BF16 tensor '" + name + "'");
    return false;
  }
  if (it->second.shape != shape) {
    const auto text = [](const std::vector<std::size_t>& dims) {
      std::string out = "[";
      for (std::size_t i = 0; i < dims.size(); ++i)
        out += (i ? "," : "") + std::to_string(dims[i]);
      return out + "]";
    };
    SetError(error_msg, "DFlash-2 tensor '" + name + "' has shape " +
                            text(it->second.shape) + "; expected " +
                            text(shape));
    return false;
  }
  destination = it->second.ref;
  return true;
}

/// A member that is absent, null, false or numerically `neutral`: a feature
/// the shared drafter does not implement stays switched off.
[[nodiscard]] bool NeutralOrAbsent(config::Object& object,
                                   const std::string& key, double neutral) {
  const json::Value* value = object.find(key);
  if (value == nullptr || value->is_null())
    return true;
  if (value->is_bool())
    return !value->as_bool();
  return value->is_number() && value->as_double() == neutral;
}

}  // namespace

std::optional<QwenDFlashWeights> QwenDFlashWeights::LoadFromSafetensors(
    const std::filesystem::path& path, std::string* error_msg) try {
  std::error_code ec;
  const bool directory = std::filesystem::is_directory(path, ec);
  const auto root = directory ? path : path.parent_path();
  const auto tensors_path = directory ? path / "model.safetensors" : path;
  const auto document =
      json::parse_file(root / "config.json", SIZE_MAX, json::ParseMode::kUtf8);
  using namespace gufo::config;
  Object cfg(document);
  Object draft(cfg.Member("dflash_config"));
  QwenDFlashWeights weights;
  auto& config = weights.config;
  auto& df_cfg = weights.dflash_config;
  ReadDraftDimensions(weights, cfg, draft);
  config.vocab_size = cfg.UInt(vocab_size);
  df_cfg.mask_token_id =
      draft.UInt(Field::Uint("mask_token_id", 0, config.vocab_size - 1));
  df_cfg.causal = cfg.find("is_causal") && cfg.Boolean("is_causal");
  std::optional<double> base, factor;
  const auto rotary_value = [](Object& object, Field field,
                               std::optional<double>& result) {
    if (object.find(field.name)) {
      const auto next = object.Number(field);
      if (result && *result != next)
        throw std::runtime_error(std::string("inconsistent DFlash-2 ") +
                                 field.name);
      result = next;
    }
  };
  rotary_value(cfg, rope_theta, base);
  rotary_value(cfg, partial_rotary_factor, factor);
  const double eps = cfg.Number(rms_norm_eps);
  const json::Value* layer_types = cfg.find("layer_types");
  bool every_layer_sliding = layer_types == nullptr || layer_types->is_null();
  if (layer_types != nullptr && layer_types->is_array()) {
    every_layer_sliding = layer_types->size() == config.num_layers;
    for (const auto& type : layer_types->items())
      every_layer_sliding =
          every_layer_sliding && type.str() == "sliding_attention";
  }
  const json::Value* draft_vocab = cfg.find("draft_vocab_size");
  // Neox rotary unless a key says otherwise; plain (not FoPE) rope.
  const auto true_or_absent = [&](Object& object, const char* key) {
    const json::Value* value = object.find(key);
    return value == nullptr || value->is_null() ||
           (value->is_bool() && value->as_bool());
  };
  bool plain_rope = true;
  for (const char* key : {"rope_scaling", "rope_parameters"}) {
    const json::Value* rope = cfg.find(key);
    if (rope == nullptr || rope->is_null())
      continue;
    Object settings(*rope);
    rotary_value(settings, rope_theta, base);
    rotary_value(settings, partial_rotary_factor, factor);
    plain_rope = (!settings.find("rope_type") ||
                  settings.Member("rope_type").require_string() == "default") &&
                 NeutralOrAbsent(settings, "use_fope", 0.0) && plain_rope;
    settings.CheckKeys();
  }
  // The shared GPU drafter implements this topology only: RMSNorm eps 1e-6
  // (DFlash executor) scaling by w (not Gemma's 1 + w), a window on every
  // layer, plain neox rotary, unbiased projections, SiLU, the target's
  // embedding and head, and no multiplier, softcap, sink bias, value scale,
  // projector or reduced draft vocabulary.
  if (!base)
    throw std::runtime_error("missing DFlash-2 rotary base");
  config.rope_theta = static_cast<float>(*base);
  const auto rotary_factor = factor.value_or(1.0);
  if (rotary_factor <= 0 || std::abs(eps - 1e-6) > 1e-9 ||
      !every_layer_sliding || !cfg.Boolean("use_sliding_window") ||
      !plain_rope || !true_or_absent(cfg, "rope_is_neox_style") ||
      !true_or_absent(cfg, "is_neox_style") ||
      !NeutralOrAbsent(cfg, "use_gemma_norm", 0.0) ||
      !NeutralOrAbsent(cfg, "attention_bias", 0.0) ||
      !NeutralOrAbsent(cfg, "has_embed_tokens", 0.0) ||
      !NeutralOrAbsent(cfg, "attention_sink_bias", 0.0) ||
      !NeutralOrAbsent(draft, "attention_sink_bias", 0.0) ||
      !NeutralOrAbsent(draft, "output_multiplier", 1.0) ||
      !NeutralOrAbsent(draft, "final_logit_softcapping", 0.0) ||
      !NeutralOrAbsent(draft, "attention_value_scale", 1.0) ||
      !NeutralOrAbsent(draft, "projector_type", 0.0) ||
      (cfg.find("hidden_act") &&
       cfg.Member("hidden_act").require_string() != "silu") ||
      (draft_vocab != nullptr && !draft_vocab->is_null() &&
       cfg.UInt(Field::Uint("draft_vocab_size", 1)) != config.vocab_size)) {
    SetError(error_msg,
             "DFlash-2 config.json selects features the drafter lacks");
    return std::nullopt;
  }

  if (cfg.find("block_size") && cfg.UInt(gguf::block_size) != df_cfg.block_size)
    throw std::runtime_error("DFlash-2 block sizes disagree");
  if (const auto* mode = draft.find("attention_mode");
      mode && mode->require_string() != "gqa")
    throw std::runtime_error("unsupported DFlash-2 attention mode");
  // Some exports repeat the target depth. Null leaves it unspecified.
  std::optional<std::uint32_t> target_depth;
  for (auto* source : {&cfg, &draft}) {
    if (const auto* v = source->find("num_target_layers"); v && !v->is_null()) {
      const auto depth = source->UInt(Field::Uint("num_target_layers", 1));
      if (target_depth && *target_depth != depth)
        throw std::runtime_error("DFlash-2 target depths disagree");
      target_depth = depth;
    }
  }
  config.rotary_dim = static_cast<std::uint32_t>(
      std::lround(rotary_factor * static_cast<double>(config.head_dim)));
  ValidateDraftRotary(config);
  // config.json target_layer_ids already name zero-based layer outputs; only
  // the GGUF converter shifts them to layer-input numbering.
  df_cfg.target_layer_ids = UIntArray(draft.Member("target_layer_ids"),
                                      Field::Uint("target_layer_ids"));
  if (df_cfg.target_layer_ids.empty() ||
      std::ranges::adjacent_find(df_cfg.target_layer_ids,
                                 std::greater_equal<>{}) !=
          df_cfg.target_layer_ids.end())
    throw std::runtime_error(
        "DFlash-2 target layer ids must be nonempty and strictly increasing");

  if (target_depth && df_cfg.target_layer_ids.back() >= *target_depth)
    throw std::runtime_error("DFlash-2 target layer exceeds the target depth");
  cfg.Optional(Field::Real("attention_dropout", 0, 1));
  cfg.Optional(Field::Uint("max_window_layers"));
  if (const auto* provenance = cfg.find("specforge_artifact")) {
    CheckKeys(*provenance,
              {"format", "version", "converter_version", "sglang_commit"});
    for (auto key : {"format", "sglang_commit"})
      if (auto* v = provenance->find(key))
        v->require_string();
    for (auto key : {"version", "converter_version"})
      if (provenance->find(key))
        UInt(*provenance, Field::Uint(key));
  }
  if (const auto* token = draft.find("mask_token"))
    token->require_string();
  cfg.CheckKeys({}, true);
  draft.CheckKeys();
  auto file = std::make_shared<SafetensorsFile>();
  if (!ReadSafetensors(tensors_path, *file, error_msg))
    return std::nullopt;
  const std::size_t hidden = config.hidden_size;
  const std::size_t intermediate = config.intermediate_size;
  const std::size_t attention = config.AttentionSize();
  const std::size_t kv =
      static_cast<std::size_t>(config.num_key_value_heads) * config.head_dim;
  const std::size_t dynamic = std::size_t{2} * df_cfg.conv_kernel_size *
                              (hidden / df_cfg.conv_group_size);
  const std::size_t vocab = config.vocab_size;
  const std::size_t rank = df_cfg.selector_rank;
  const std::vector<std::size_t> conv_base{2U, df_cfg.conv_kernel_size, hidden};
  const auto& f = *file;
  // Hugging Face names. The layouts equal the GGUF tensors': matrices
  // [out][in], codebooks [vocab][rank], conv bases [side][tap][hidden].
  if (!BindSafetensor(f, "candidate_selector.predecessor_codebook",
                      {vocab, rank}, weights.selector_predecessor, error_msg) ||
      !BindSafetensor(f, "candidate_selector.successor_codebook", {vocab, rank},
                      weights.selector_successor, error_msg) ||
      !BindSafetensor(f, "candidate_selector.hidden_projection.weight",
                      {rank, hidden}, weights.selector_hidden, error_msg) ||
      !BindSafetensor(f, "fc.weight",
                      {hidden, df_cfg.target_layer_ids.size() * hidden},
                      weights.fc_projection, error_msg) ||
      !BindSafetensor(f, "hidden_norm.weight", {hidden}, weights.fc_norm,
                      error_msg) ||
      !BindSafetensor(f, "norm.weight", {hidden}, weights.output_norm,
                      error_msg)) {
    return std::nullopt;
  }
  weights.layers.resize(df_cfg.num_layers);
  for (std::uint32_t i = 0; i < df_cfg.num_layers; ++i) {
    const std::string prefix = "layers." + std::to_string(i) + ".";
    auto& layer = weights.layers[i];
    auto& t = layer.transformer;
    t.is_full_attention = true;
    const struct {
      const char* name;
      std::vector<std::size_t> shape;
      models::QwenTensorRef* destination;
    } bindings[] = {
        {"input_layernorm.weight", {hidden}, &t.attn_norm},
        {"self_attn.q_proj.weight", {attention, hidden}, &t.attn_q},
        {"self_attn.k_proj.weight", {kv, hidden}, &t.attn_k},
        {"self_attn.v_proj.weight", {kv, hidden}, &t.attn_v},
        {"self_attn.o_proj.weight", {hidden, attention}, &t.attn_output},
        {"self_attn.q_norm.weight", {config.head_dim}, &t.attn_q_norm},
        {"self_attn.k_norm.weight", {config.head_dim}, &t.attn_k_norm},
        {"post_attention_layernorm.weight", {hidden}, &t.ffn_norm},
        {"mlp.gate_proj.weight", {intermediate, hidden}, &t.ffn_gate},
        {"mlp.up_proj.weight", {intermediate, hidden}, &t.ffn_up},
        {"mlp.down_proj.weight", {hidden, intermediate}, &t.ffn_down},
        {"attention_conv.base_kernel", conv_base, &layer.attention_conv_base},
        {"attention_conv.kernel_projection.weight",
         {dynamic, hidden},
         &layer.attention_conv_projection},
        {"mlp_conv.base_kernel", conv_base, &layer.ffn_conv_base},
        {"mlp_conv.kernel_projection.weight",
         {dynamic, hidden},
         &layer.ffn_conv_projection},
    };
    for (const auto& binding : bindings) {
      if (!BindSafetensor(f, prefix + binding.name, binding.shape,
                          *binding.destination, error_msg))
        return std::nullopt;
    }
  }
  weights.storage = std::move(file);
  return weights;
} catch (const std::exception& e) {
  SetError(error_msg, e.what());
  return std::nullopt;
}

}  // namespace gufo::speculative
