// Hugging Face (safetensors) loader of DFlash-2 drafters. The GGUF loader is
// in dflash_weights.cpp; both fill the same QwenDFlashWeights.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/core/json.hpp"
#include "src/core/platform/mapped_file.hpp"
#include "src/models/qwen/dflash_weights.hpp"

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
  std::uint64_t header_size = 0;
  std::memcpy(&header_size, base, sizeof(header_size));
  if (header_size == 0 || header_size > (64U << 20U) ||
      header_size > size - 8) {
    SetError(error_msg, path.string() + ": invalid safetensors header size");
    return false;
  }
  json::Value header;
  try {
    header = json::parse(
        std::string_view(reinterpret_cast<const char*>(base) + 8, header_size));
  } catch (const std::exception& e) {
    SetError(error_msg, path.string() + ": " + e.what());
    return false;
  }
  if (!header.is_object()) {
    SetError(error_msg,
             path.string() + ": safetensors header is not an object");
    return false;
  }
  const std::size_t payload = size - 8 - header_size;
  const std::uint8_t* payload_base = base + 8 + header_size;
  constexpr auto kInvalid = std::numeric_limits<std::size_t>::max();
  for (const auto& [name, entry] : header.members()) {
    if (name == "__metadata__")
      continue;
    const std::string dtype = entry.member_str("dtype");
    const json::Value* shape = entry.find("shape");
    const json::Value* offsets = entry.find("data_offsets");
    if (shape == nullptr || !shape->is_array() || offsets == nullptr ||
        !offsets->is_array() || offsets->size() != 2) {
      SetError(error_msg, path.string() + ": invalid entry " + name);
      return false;
    }
    std::size_t elements = 1;
    std::vector<std::size_t> dims;
    for (const auto& dim : shape->items()) {
      const std::size_t value = dim.as_size(0);
      if (value == 0 || elements > kInvalid / value) {
        SetError(error_msg, path.string() + ": invalid shape of " + name);
        return false;
      }
      elements *= value;
      dims.push_back(value);
    }
    const std::size_t begin = offsets->items()[0].as_size(kInvalid);
    const std::size_t end = offsets->items()[1].as_size(kInvalid);
    if (begin > end || end > payload) {
      SetError(error_msg, path.string() + ": tensor " + name +
                              " lies outside the payload");
      return false;
    }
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
    if (elements > kInvalid / element_bytes ||
        end - begin != elements * element_bytes) {
      SetError(error_msg,
               path.string() + ": tensor " + name + " has a wrong byte size");
      return false;
    }
    out.tensors.emplace(name, SafetensorsTensor{
                                  .ref =
                                      {
                                          .data = payload_base + begin,
                                          .type = type,
                                          .num_elements = elements,
                                          .available_bytes = payload - begin,
                                      },
                                  .shape = std::move(dims),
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

/// A required nonnegative integer member of `object` within uint32.
[[nodiscard]] std::optional<std::uint32_t> ConfigUint32(
    const json::Value& object, const std::string& key, std::string* error_msg) {
  const json::Value* value = object.find(key);
  constexpr auto kInvalid = std::numeric_limits<std::size_t>::max();
  const std::size_t number =
      value != nullptr ? value->as_size(kInvalid) : kInvalid;
  if (number > std::numeric_limits<std::uint32_t>::max()) {
    SetError(error_msg, "DFlash-2 config.json lacks a valid '" + key + "'");
    return std::nullopt;
  }
  return static_cast<std::uint32_t>(number);
}

/// A member that is absent, null, false or numerically `neutral`: a feature
/// the shared drafter does not implement stays switched off.
[[nodiscard]] bool NeutralOrAbsent(const json::Value& object,
                                   const std::string& key, double neutral) {
  const json::Value* value = object.find(key);
  if (value == nullptr || value->is_null())
    return true;
  if (value->is_bool())
    return !value->as_bool();
  return value->is_number() && value->as_double() == neutral;
}

[[nodiscard]] std::optional<json::Value> ReadJsonFile(
    const std::filesystem::path& path, std::string* error_msg) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    SetError(error_msg, "DFlash-2 checkpoint lacks " + path.string());
    return std::nullopt;
  }
  std::ostringstream text;
  text << in.rdbuf();
  try {
    return json::parse(text.str());
  } catch (const std::exception& e) {
    SetError(error_msg, path.string() + ": " + e.what());
    return std::nullopt;
  }
}

}  // namespace

bool QwenDFlashWeights::IsSafetensors(const std::filesystem::path& path) {
  std::error_code ec;
  return std::filesystem::is_directory(path, ec) ||
         path.extension() == ".safetensors";
}

std::optional<QwenDFlashWeights> QwenDFlashWeights::LoadFromSafetensors(
    const std::filesystem::path& path, std::string* error_msg) {
  std::error_code ec;
  const bool directory = std::filesystem::is_directory(path, ec);
  const auto root = directory ? path : path.parent_path();
  const auto tensors_path = directory ? path / "model.safetensors" : path;
  const auto parsed = ReadJsonFile(root / "config.json", error_msg);
  if (!parsed)
    return std::nullopt;
  const json::Value& cfg = *parsed;
  const json::Value* dflash = cfg.find("dflash_config");
  if (!cfg.is_object() || dflash == nullptr || !dflash->is_object()) {
    SetError(error_msg, "DFlash-2 config.json lacks dflash_config");
    return std::nullopt;
  }

  const auto hidden_size = ConfigUint32(cfg, "hidden_size", error_msg);
  const auto intermediate_size =
      ConfigUint32(cfg, "intermediate_size", error_msg);
  const auto num_attention_heads =
      ConfigUint32(cfg, "num_attention_heads", error_msg);
  const auto num_key_value_heads =
      ConfigUint32(cfg, "num_key_value_heads", error_msg);
  const auto head_dim = ConfigUint32(cfg, "head_dim", error_msg);
  const auto num_layers = ConfigUint32(cfg, "num_hidden_layers", error_msg);
  const auto context_length =
      ConfigUint32(cfg, "max_position_embeddings", error_msg);
  const auto vocab_size = ConfigUint32(cfg, "vocab_size", error_msg);
  const auto sliding_window = ConfigUint32(cfg, "sliding_window", error_msg);
  const auto block_size = ConfigUint32(*dflash, "block_size", error_msg);
  const auto mask_token_id = ConfigUint32(*dflash, "mask_token_id", error_msg);
  const auto conv_kernel_size =
      ConfigUint32(*dflash, "conv_kernel_size", error_msg);
  const auto conv_group_size =
      ConfigUint32(*dflash, "conv_group_size", error_msg);
  const auto selector_rank = ConfigUint32(*dflash, "selector_rank", error_msg);
  const auto selector_top_k =
      ConfigUint32(*dflash, "selector_top_k", error_msg);
  if (!hidden_size || !intermediate_size || !num_attention_heads ||
      !num_key_value_heads || !head_dim || !num_layers || !context_length ||
      !vocab_size || !sliding_window || !block_size || !mask_token_id ||
      !conv_kernel_size || !conv_group_size || !selector_rank ||
      !selector_top_k) {
    return std::nullopt;
  }
  const double rope_theta = cfg.member_double("rope_theta", 0.0);
  // Top-level, else nested in rope_parameters / rope_scaling.
  double rotary_factor = 1.0;
  if (cfg.find("partial_rotary_factor") != nullptr) {
    rotary_factor = cfg.member_double("partial_rotary_factor", 1.0);
  } else {
    for (const char* key : {"rope_parameters", "rope_scaling"}) {
      const json::Value* rope = cfg.find(key);
      if (rope != nullptr && rope->is_object() &&
          rope->find("partial_rotary_factor") != nullptr) {
        rotary_factor = rope->member_double("partial_rotary_factor", 1.0);
        break;
      }
    }
  }
  const double eps = cfg.member_double("rms_norm_eps", 0.0);
  const json::Value* layer_types = cfg.find("layer_types");
  bool every_layer_sliding = layer_types == nullptr || layer_types->is_null();
  if (layer_types != nullptr && layer_types->is_array()) {
    every_layer_sliding = layer_types->size() == *num_layers;
    for (const auto& type : layer_types->items())
      every_layer_sliding =
          every_layer_sliding && type.str() == "sliding_attention";
  }
  const json::Value* use_window = cfg.find("use_sliding_window");
  const json::Value* draft_vocab = cfg.find("draft_vocab_size");
  // Neox rotary unless a key says otherwise; plain (not FoPE) rope.
  const auto true_or_absent = [&](const json::Value& object, const char* key) {
    const json::Value* value = object.find(key);
    return value == nullptr || value->is_null() ||
           (value->is_bool() && value->as_bool());
  };
  bool plain_rope = true;
  for (const char* key : {"rope_scaling", "rope_parameters"}) {
    const json::Value* rope = cfg.find(key);
    if (rope == nullptr || rope->is_null())
      continue;
    plain_rope = plain_rope && rope->is_object() &&
                 rope->member_str("rope_type", "default") == "default" &&
                 NeutralOrAbsent(*rope, "use_fope", 0.0);
  }
  // The shared GPU drafter implements this topology only: RMSNorm eps 1e-6
  // (DFlash executor) scaling by w (not Gemma's 1 + w), a window on every
  // layer, plain neox rotary, unbiased projections, SiLU, the target's
  // embedding and head, and no multiplier, softcap, sink bias, value scale,
  // projector or reduced draft vocabulary.
  if (!(rope_theta > 0.0) || !(rotary_factor > 0.0 && rotary_factor <= 1.0) ||
      std::abs(eps - 1e-6) > 1e-9 || !every_layer_sliding ||
      use_window == nullptr || !use_window->as_bool() || !plain_rope ||
      !true_or_absent(cfg, "rope_is_neox_style") ||
      !true_or_absent(cfg, "is_neox_style") ||
      !NeutralOrAbsent(cfg, "use_gemma_norm", 0.0) ||
      !NeutralOrAbsent(cfg, "attention_bias", 0.0) ||
      !NeutralOrAbsent(cfg, "has_embed_tokens", 0.0) ||
      !NeutralOrAbsent(cfg, "attention_sink_bias", 0.0) ||
      !NeutralOrAbsent(*dflash, "attention_sink_bias", 0.0) ||
      !NeutralOrAbsent(*dflash, "output_multiplier", 1.0) ||
      !NeutralOrAbsent(*dflash, "final_logit_softcapping", 0.0) ||
      !NeutralOrAbsent(*dflash, "attention_value_scale", 1.0) ||
      !NeutralOrAbsent(*dflash, "projector_type", 0.0) ||
      cfg.member_str("hidden_act", "silu") != "silu" ||
      (draft_vocab != nullptr && !draft_vocab->is_null() &&
       draft_vocab->as_size(0) != *vocab_size)) {
    SetError(error_msg,
             "DFlash-2 config.json selects features the drafter lacks");
    return std::nullopt;
  }

  models::qwen::ModelConfig config;
  config.architecture = "dflash";
  config.hidden_size = *hidden_size;
  config.intermediate_size = *intermediate_size;
  config.num_attention_heads = *num_attention_heads;
  config.num_key_value_heads = *num_key_value_heads;
  config.head_dim = *head_dim;
  config.rotary_dim = static_cast<std::uint32_t>(
      std::lround(rotary_factor * static_cast<double>(*head_dim)));
  config.rope_theta = static_cast<float>(rope_theta);
  config.context_length = *context_length;
  config.num_layers = *num_layers;
  config.vocab_size = *vocab_size;
  config.full_attention_interval = 1;
  config.mtp_num_layers = 0;
  if (config.hidden_size == 0 || config.intermediate_size == 0 ||
      config.num_attention_heads == 0 || config.num_key_value_heads == 0 ||
      config.head_dim == 0 || config.num_layers == 0 ||
      config.vocab_size == 0 ||
      config.num_attention_heads % config.num_key_value_heads != 0 ||
      config.rotary_dim == 0 || config.rotary_dim > config.head_dim ||
      (config.rotary_dim % 2U) != 0) {
    SetError(error_msg, "DFlash-2 config.json has an invalid topology");
    return std::nullopt;
  }

  QwenDFlashWeights weights;
  weights.config = config;
  auto& df_cfg = weights.dflash_config;
  df_cfg.block_size = *block_size;
  df_cfg.mask_token_id = static_cast<tokenization::TokenId>(*mask_token_id);
  df_cfg.conv_kernel_size = *conv_kernel_size;
  df_cfg.conv_group_size = *conv_group_size;
  df_cfg.selector_rank = *selector_rank;
  df_cfg.selector_top_k = *selector_top_k;
  df_cfg.sliding_window = *sliding_window;
  df_cfg.num_layers = config.num_layers;
  const json::Value* causal = cfg.find("is_causal");
  df_cfg.causal = causal != nullptr && causal->as_bool();
  if (df_cfg.block_size < 2 || df_cfg.conv_kernel_size == 0 ||
      df_cfg.conv_group_size == 0 ||
      config.hidden_size % df_cfg.conv_group_size != 0 ||
      df_cfg.selector_rank == 0 || df_cfg.selector_top_k == 0 ||
      df_cfg.selector_top_k > 16U ||
      df_cfg.sliding_window < df_cfg.block_size ||
      *mask_token_id >= config.vocab_size) {
    SetError(error_msg,
             "DFlash-2 config.json has an invalid diffusion topology");
    return std::nullopt;
  }
  // config.json target_layer_ids already name zero-based layer outputs; only
  // the GGUF converter shifts them to layer-input numbering.
  const json::Value* layers = dflash->find("target_layer_ids");
  if (layers == nullptr || !layers->is_array() || layers->empty()) {
    SetError(error_msg, "DFlash-2 config.json lacks target_layer_ids");
    return std::nullopt;
  }
  for (const auto& layer : layers->items()) {
    const std::size_t id =
        layer.as_size(std::numeric_limits<std::size_t>::max());
    if (id > std::numeric_limits<std::uint32_t>::max() ||
        (!df_cfg.target_layer_ids.empty() &&
         id <= df_cfg.target_layer_ids.back())) {
      SetError(error_msg,
               "DFlash-2 target layer ids must be strictly increasing");
      return std::nullopt;
    }
    df_cfg.target_layer_ids.push_back(static_cast<std::uint32_t>(id));
  }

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
}

}  // namespace gufo::speculative
