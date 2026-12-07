// Hugging Face (safetensors) loader of DFlash-2 drafters. The GGUF loader is
// in dflash_weights.cpp; both fill the same QwenDFlashWeights.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/core/config_schema.hpp"
#include "src/core/json.hpp"
#include "src/core/weight_tensors.hpp"
#include "src/families/qwen/dflash/config.hpp"
#include "src/families/qwen/dflash/weight_map.hpp"

namespace gufo::speculative {
namespace {

void SetError(std::string* error_msg, std::string message) {
  if (error_msg != nullptr)
    *error_msg = std::move(message);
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
  using namespace core::weights;
  MappedWeights file;
  file.LoadShard(tensors_path, {.require_explicit_shape = true,
                                .f32_bf16_only = true,
                                .header_limit = 64U << 20U});
  BindDraftWeights(
      weights, false,
      [&](TensorRef& ref, const std::string& name,
          std::initializer_list<std::size_t> shape, UploadRole) {
        const auto* tensor = file.store->Find(name);
        if (!tensor)
          throw std::runtime_error(
              "DFlash-2 safetensors lacks the F32/BF16 tensor '" + name + "'");
        if (!std::ranges::equal(tensor->shape, shape))
          throw std::runtime_error("DFlash-2 tensor '" + name +
                                   "' has an unexpected shape");
        ref = {.data = tensor->data,
               .type = tensor->dtype == DType::kF32 ? core::GgmlType::kF32
                                                    : core::GgmlType::kBF16,
               .num_elements = *tensor->NumElements(),
               .available_bytes = static_cast<std::size_t>(tensor->byte_count)};
      });
  weights.storage = std::move(file.mappings.front());
  return weights;
} catch (const std::exception& e) {
  SetError(error_msg, e.what());
  return std::nullopt;
}

}  // namespace gufo::speculative
