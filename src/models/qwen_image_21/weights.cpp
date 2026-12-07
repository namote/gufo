#include "src/models/qwen_image_21/weights.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <set>
#include <stdexcept>

#include "src/core/config_schema.hpp"
#include "src/core/mapped_prefetch.hpp"
#include "src/core/platform/mapped_file.hpp"
#include "src/core/safetensors_reader.hpp"
#include "src/families/qwen/vision/config.hpp"

namespace gufo::models::qwen_image_21 {
namespace {

namespace cfg = gufo::config;

void Require(const json::Value& object, cfg::Schema fields, cfg::Schema other,
             bool hf = false) {
  if (!cfg::Matches(object, fields, other, hf))
    throw std::runtime_error("unsupported Qwen-Image configuration");
}
}  // namespace

json::Value ReadJson(const std::filesystem::path& path) {
  return json::parse_file(path, 32 << 20, json::ParseMode::kUtf8);
}

bool AcceptsPipeline(const std::filesystem::path& root) {
  if (!std::filesystem::exists(root / "model_index.json"))
    return false;
  const auto index = ReadJson(root / "model_index.json");
  return index.member_str("_class_name") == "QwenImage21Pipeline";
}

Weights::Weights(const std::filesystem::path& root) {
  if (!AcceptsPipeline(root))
    throw std::runtime_error("expected a Qwen-Image-2.1 Diffusers directory");
  const auto dit = ReadJson(root / "transformer/config.json");
  Require(dit,
          {{"num_layers", 32},
           {cfg::num_attention_heads, 32},
           {"attention_head_dim", 128},
           {"context_in_dim", 4096},
           {"in_channels", 64},
           {"out_channels", 64},
           {"patch_size", 1},
           {"mlp_ratio", 3},
           {"eps", 1e-6},
           {"causal_condition", true},
           {"axes_dims_rope", {16, 56, 56}}},
          {"_class_name", "_diffusers_version"});
  const auto text = ReadJson(root / "text_encoder/config.json");
  Require(text, {{"model_type", "qwen3_vl"}},
          {{"image_token_id", 151655},
           {"video_token_id", 151656},
           {"vision_end_token_id", 151653},
           {"vision_start_token_id", 151652},
           "text_config",
           "vision_config"},
          true);
  const auto& tc = cfg::Member(text, "text_config");
  Require(tc,
          {{cfg::hidden_size, 4096},
           {cfg::intermediate_size, 12288},
           {cfg::num_hidden_layers, 36},
           {cfg::num_attention_heads, 32},
           {cfg::num_key_value_heads, 8},
           {cfg::head_dim, 128},
           {cfg::vocab_size, 151936},
           {cfg::rms_norm_eps, 1e-6},
           {cfg::rope_theta, 5000000},
           {"hidden_act", "silu"},
           {"attention_bias", false}},
          {"rope_scaling",
           {"attention_dropout", 0},
           {cfg::max_position_embeddings, 262144}},
          true);
  const auto& rope = cfg::Member(tc, "rope_scaling");
  Require(rope,
          {{"rope_type", "default"},
           {"mrope_interleaved", true},
           {"mrope_section", {24, 20, 20}}},
          {});
  qwen::vision::ValidateVisionConfig(cfg::Member(text, "vision_config"), 4096,
                                     {8, 16, 24});
  const auto vae = ReadJson(root / "vae/config.json");
  Require(vae,
          {{"z_dim", 64},
           {"base_dim", 96},
           {"decoder_base_dim", 144},
           {"in_channels", 4},
           {"out_channels", 4},
           {"num_res_blocks", 2},
           {"scale_factor_spatial", 16},
           {"is_residual", true},
           {"dim_mult", {1, 2, 4, 8, 8}},
           {"temperal_downsample", {false, true, true, true}},
           {"attn_scales", {}}},
          {"_class_name",
           "_diffusers_version",
           "latents_mean",
           "latents_std",
           {"dropout", 0},
           {"patch_size", nullptr},
           {"scale_factor_temporal", 8}});
  cfg::ReadLatents(vae, latent_mean_, latent_deviation_);
  const auto scheduler = ReadJson(root / "scheduler/scheduler_config.json");
  Require(scheduler,
          {{"base_image_seq_len", 256},
           {"max_image_seq_len", 8192},
           {"base_shift", 0.5},
           {"max_shift", 0.9},
           {"shift_terminal", 0.02},
           {"num_train_timesteps", 1000},
           {"time_shift_type", "exponential"},
           {"use_dynamic_shifting", true},
           {"invert_sigmas", false},
           {"stochastic_sampling", false},
           {"use_beta_sigmas", false},
           {"use_exponential_sigmas", false},
           {"use_karras_sigmas", false}},
          {"_class_name", "_diffusers_version", "shift"});
  const auto processor = ReadJson(root / "processor/preprocessor_config.json");
  qwen::vision::ValidateProcessorConfig(
      processor, {"do_convert_rgb", "do_resize", "do_normalize", "do_rescale",
                  "rescale_factor"});
  for (const auto& [component, filename] :
       {std::pair{"text_encoder", "model.safetensors.index.json"},
        {"transformer", "diffusion_pytorch_model.safetensors.index.json"}}) {
    const auto manifest = ReadJson(root / component / filename);
    const auto* weight_map = manifest.find("weight_map");
    if (!weight_map || !weight_map->is_object())
      throw std::runtime_error("missing safetensors weight map");
    std::set<std::string> shards;
    for (const auto& [name, file] : weight_map->members()) {
      (void)name;
      if (!file.is_string() ||
          std::filesystem::path(file.str()).filename().string() != file.str())
        throw std::runtime_error("invalid safetensors shard path");
      shards.insert(file.str());
    }
    for (const auto& shard : shards)
      Load(root / component / shard, std::string(component) + ".");
    for (const auto& [name, file] : weight_map->members()) {
      (void)file;
      if (!Contains(std::string(component) + "." + name))
        throw std::runtime_error("missing safetensors tensor " + name);
    }
  }
  Load(root / "vae/diffusion_pytorch_model.safetensors", "vae.");
}

void Weights::Load(const std::filesystem::path& path,
                   const std::string& prefix) {
  std::string open_error;
  auto mapped = platform::RawMappedFile::OpenShared(
      path, platform::MapHint::kNone, &open_error);
  if (!mapped || mapped->size < 8)
    throw std::runtime_error(open_error.empty()
                                 ? "invalid safetensors file " + path.string()
                                 : "cannot open " + path.string() + ": " +
                                       open_error);
  const auto size = mapped->size;
  const auto* data = static_cast<const std::byte*>(mapped->data);
  const auto reader = core::SafetensorsReader::Read(data, size, 32U << 20U);
  const auto payload_size = reader.payload_size;
  std::vector<std::pair<std::size_t, std::size_t>> ranges;
  for (const auto& [name, entry] : reader.header.members()) {
    if (name == "__metadata__")
      continue;
    const auto layout =
        core::SafetensorsReader::Decode(entry, [](const json::Value& number) {
          return static_cast<std::uint64_t>(cfg::CheckedNumber(
              number, cfg::Field::Uint("tensor extent", 0, 1ULL << 40)));
        });
    if (!layout || layout->shape.size() > 5)
      throw std::runtime_error("invalid tensor layout " + name);
    if (layout->dtype != "BF16" && layout->dtype != "F32")
      throw std::runtime_error("unsupported Qwen-Image weight dtype " +
                               layout->dtype);
    Weight weight;
    weight.bf16 = layout->dtype == "BF16";
    for (const auto value : layout->shape) {
      if (!value || value > std::numeric_limits<int>::max())
        throw std::runtime_error("invalid tensor shape " + name);
      weight.shape.push_back(static_cast<int>(value));
    }
    if (!layout->InBounds(payload_size) ||
        !layout->MatchesBytes(weight.bf16 ? 2 : 4))
      throw std::runtime_error("invalid tensor extent " + name);
    const auto begin = layout->begin, end = layout->end;
    const auto bytes = end - begin;
    weight.data = data + reader.payload_offset + begin;
    weight.bytes = bytes;
    ranges.emplace_back(begin, end);
    if (!weights_.emplace(prefix + name, std::move(weight)).second)
      throw std::runtime_error("duplicate tensor " + name);
  }
  std::sort(ranges.begin(), ranges.end());
  std::size_t cursor = 0;
  for (auto [begin, end] : ranges) {
    if (begin != cursor)
      throw std::runtime_error("noncontiguous safetensors payload");
    cursor = end;
  }
  if (cursor != payload_size)
    throw std::runtime_error("unexpected safetensors data");
  mappings_.push_back(std::move(mapped));
  regions_.emplace_back(static_cast<const std::byte*>(data), size);
}

void Weights::Prefetch(std::string_view prefix) const {
  for (const auto region : regions_) {
    const auto base = reinterpret_cast<std::uintptr_t>(region.data());
    std::size_t begin = region.size(), end = 0;
    for (auto it = weights_.lower_bound(prefix);
         it != weights_.end() && it->first.starts_with(prefix); ++it) {
      const auto address = reinterpret_cast<std::uintptr_t>(it->second.data);
      if (address < base || address - base >= region.size())
        continue;
      const auto offset = address - base;
      begin = std::min(begin, offset);
      end = std::max(end, offset + it->second.bytes);
    }
    if (end > begin)
      core::PrefaultMappedRange(region.data() + begin, end - begin);
  }
}

const Weight& Weights::Get(std::string_view name) const {
  const auto it = weights_.find(name);
  if (it == weights_.end())
    throw std::runtime_error("missing Qwen-Image tensor " + std::string(name));
  return it->second;
}

bool Weights::Contains(std::string_view name) const {
  return weights_.contains(name);
}

}  // namespace gufo::models::qwen_image_21
