#include "src/models/qwen/native_weights.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

#include "src/core/gguf_config_schema.hpp"
#include "src/core/quant/exl3/format.hpp"
#include "src/core/quant/exl3/layout.hpp"
#include "src/core/quant/host_convert.hpp"
#include "src/families/qwen/native_pack.hpp"
#include "src/models/qwen/weight_map.hpp"

namespace gufo::models::qwen_exl3 {
namespace {

namespace exl3 = quant::exl3;

// How a dimension is permuted from Hugging Face order to GGUF order.
enum class Reorder : std::uint8_t {
  kNone,
  kVHeads,   // whole dimension: V heads of head_v_dim, grouped -> tiled
  kVScalar,  // whole dimension: one value per V head
  kQkvV,     // only the V part after q and k (2 * nk * hk entries)
  kConvV,    // conv channels: V part after q and k channels
};

enum class Kind : std::uint8_t {
  kLinear,       // EXL3 projection -> BF16 [out][in]
  kBf16Copy,     // BF16 tensor copied as is
  kF16ToBf16,    // unquantized F16 matrix [out][in] -> BF16
  kNormPlusOne,  // BF16 norm -> F32 w + 1
  kToF32,        // BF16 vector -> F32
  kNegExp,       // A_log -> F32 -exp(w)
  kConv,         // conv1d [ch, 1, kernel] -> F32 [ch][kernel]
};

struct Recipe {
  Kind kind = Kind::kLinear;
  std::string source;                  // module (kLinear) or tensor name
  Reorder out_order = Reorder::kNone;  // rows (output features)
  Reorder in_order = Reorder::kNone;   // columns (input features)
};

bool AcceptsWidth(Reorder order, std::size_t width, const Geometry& g) {
  if (order == Reorder::kNone)
    return true;
  const auto v = static_cast<std::size_t>(g.num_v_heads);
  if (order == Reorder::kVScalar)
    return width == v;
  const auto channels = v * g.head_v_dim;
  if (order == Reorder::kVHeads)
    return width == channels;
  return width ==
         2 * static_cast<std::size_t>(g.num_k_heads) * g.head_k_dim + channels;
}

// Destination index of Hugging Face index `index` under `order` for a
// dimension of `size` entries.
std::size_t Destination(Reorder order, std::size_t index, std::size_t size,
                        const Geometry& g) {
  if (order == Reorder::kNone) {
    return index;
  }
  const auto nk = static_cast<std::size_t>(g.num_k_heads);
  auto tiled = [&](std::size_t i, std::size_t head_dim) {
    return exl3::TiledVHeadIndex(i, head_dim, nk,
                                 static_cast<std::size_t>(g.num_v_heads));
  };
  const auto qk = 2 * nk * static_cast<std::size_t>(g.head_k_dim);
  switch (order) {
    case Reorder::kNone:
      return index;
    case Reorder::kVHeads:
      return tiled(index, static_cast<std::size_t>(g.head_v_dim));
    case Reorder::kVScalar:
      return tiled(index, 1);
    case Reorder::kQkvV:
    case Reorder::kConvV:
      if (index < qk || size <= qk) {
        return index;
      }
      return qk + tiled(index - qk, static_cast<std::size_t>(g.head_v_dim));
  }
  return index;
}

std::optional<Recipe> RecipeFor(std::string_view name, const Geometry& g,
                                const exl3::Checkpoint& checkpoint) {
  const std::string lm = "model.language_model.";
  if (name == "token_embd.weight") {
    return Recipe{Kind::kBf16Copy, lm + "embed_tokens.weight"};
  }
  if (name == "output_norm.weight") {
    return Recipe{Kind::kNormPlusOne, lm + "norm.weight"};
  }
  if (name == "output.weight") {
    return Recipe{Kind::kLinear, "lm_head"};
  }
  if (!name.starts_with("blk.")) {
    return std::nullopt;
  }
  const auto dot = name.find('.', 4);
  if (dot == std::string_view::npos) {
    return std::nullopt;
  }
  const int layer = std::stoi(std::string(name.substr(4, dot - 4)));
  const std::string rest(name.substr(dot + 1));
  const bool mtp = layer == g.num_layers;
  if (layer < 0 || layer > g.num_layers) {
    return std::nullopt;
  }
  const std::string p = mtp ? std::string("mtp.layers.0.")
                            : lm + "layers." + std::to_string(layer) + ".";
  if (mtp) {
    if (rest == "nextn.eh_proj.weight")
      return Recipe{Kind::kLinear, "mtp.fc"};
    if (rest == "nextn.enorm.weight")
      return Recipe{Kind::kNormPlusOne, "mtp.pre_fc_norm_embedding.weight"};
    if (rest == "nextn.hnorm.weight")
      return Recipe{Kind::kNormPlusOne, "mtp.pre_fc_norm_hidden.weight"};
    if (rest == "nextn.shared_head_norm.weight")
      return Recipe{Kind::kNormPlusOne, "mtp.norm.weight"};
  }
  if (rest == "attn_norm.weight")
    return Recipe{Kind::kNormPlusOne, p + "input_layernorm.weight"};
  if (rest == "post_attention_norm.weight")
    return Recipe{Kind::kNormPlusOne, p + "post_attention_layernorm.weight"};
  if (rest == "ffn_gate.weight")
    return Recipe{Kind::kLinear, p + "mlp.gate_proj"};
  if (rest == "ffn_up.weight")
    return Recipe{Kind::kLinear, p + "mlp.up_proj"};
  if (rest == "ffn_down.weight")
    return Recipe{Kind::kLinear, p + "mlp.down_proj"};
  // Full attention.
  if (rest == "attn_q.weight")
    return Recipe{Kind::kLinear, p + "self_attn.q_proj"};
  if (rest == "attn_k.weight")
    return Recipe{Kind::kLinear, p + "self_attn.k_proj"};
  if (rest == "attn_v.weight")
    return Recipe{Kind::kLinear, p + "self_attn.v_proj"};
  if (rest == "attn_output.weight")
    return Recipe{Kind::kLinear, p + "self_attn.o_proj"};
  if (rest == "attn_q_norm.weight")
    return Recipe{Kind::kNormPlusOne, p + "self_attn.q_norm.weight"};
  if (rest == "attn_k_norm.weight")
    return Recipe{Kind::kNormPlusOne, p + "self_attn.k_norm.weight"};
  // Linear attention (gated delta net).
  const std::string la = p + "linear_attn.";
  if (rest == "attn_qkv.weight")
    return Recipe{Kind::kLinear, la + "in_proj_qkv", Reorder::kQkvV};
  if (rest == "attn_gate.weight")
    return Recipe{Kind::kLinear, la + "in_proj_z", Reorder::kVHeads};
  if (rest == "ssm_out.weight")
    return Recipe{Kind::kLinear, la + "out_proj", Reorder::kNone,
                  Reorder::kVHeads};
  if (rest == "ssm_alpha.weight")
    return Recipe{Kind::kF16ToBf16, la + "in_proj_a.weight", Reorder::kVScalar};
  if (rest == "ssm_beta.weight")
    return Recipe{Kind::kF16ToBf16, la + "in_proj_b.weight", Reorder::kVScalar};
  if (rest == "ssm_a")
    return Recipe{Kind::kNegExp, la + "A_log", Reorder::kVScalar};
  if (rest == "ssm_dt.bias")
    return Recipe{Kind::kToF32, la + "dt_bias", Reorder::kVScalar};
  if (rest == "ssm_conv1d.weight")
    return Recipe{Kind::kConv, la + "conv1d.weight", Reorder::kConvV};
  if (rest == "ssm_norm.weight")
    return Recipe{Kind::kToF32, la + "norm.weight"};
  (void)checkpoint;
  return std::nullopt;
}

std::vector<std::size_t> Permutation(Reorder order, std::size_t width,
                                     const Geometry& geometry) {
  std::vector<std::size_t> destination;
  if (order != Reorder::kNone) {
    destination.resize(width);
    for (std::size_t i = 0; i < width; ++i)
      destination[i] = Destination(order, i, width, geometry);
  }
  return destination;
}

std::size_t ElementBytes(core::GgmlType type) {
  return type == core::GgmlType::kF32 ? 4 : 2;
}

}  // namespace

std::optional<Geometry> GeometryFromGguf(const core::GgufReader& reader,
                                         std::string* error) try {
  namespace gg = gufo::config::gguf;
  gg::Reader r(reader, "qwen35");
  const auto blocks = r.UInt(gufo::config::num_hidden_layers),
             nextn = r.Optional(gg::mtp, 0U);
  const auto groups = r.UInt(gufo::config::linear_num_key_heads),
             rank = r.UInt(gufo::config::linear_num_value_heads);
  const auto state = r.UInt(gufo::config::linear_key_head_dim),
             inner = r.UInt(gg::inner);
  if (nextn >= blocks || rank % groups || inner % rank ||
      std::max({blocks, groups, rank, state, inner}) >
          std::numeric_limits<int>::max())
    throw std::runtime_error("invalid ssm geometry");
  Geometry g;
  g.num_layers = static_cast<int>(blocks - nextn);
  g.num_k_heads = static_cast<int>(groups);
  g.num_v_heads = static_cast<int>(rank);
  g.head_k_dim = static_cast<int>(state);
  g.head_v_dim = static_cast<int>(inner / rank);
  return g;
} catch (const std::runtime_error& e) {
  if (error)
    *error = e.what();
  return std::nullopt;
}

std::optional<TensorPlan> Source::Plan(std::string_view gguf_name,
                                       std::string* error) const {
  const auto recipe = RecipeFor(gguf_name, geometry_, checkpoint_);
  auto fail = [&](const std::string& why) -> std::optional<TensorPlan> {
    if (error != nullptr)
      *error = std::string(gguf_name) + ": " + why;
    return std::nullopt;
  };
  if (!recipe)
    return fail("no native source mapping");
  TensorPlan plan;
  plan.gguf_name = std::string(gguf_name);
  if (recipe->kind == Kind::kLinear) {
    if (!checkpoint_.IsQuantized(recipe->source))
      return fail("no native linear " + recipe->source);
    const auto lin = checkpoint_.GetLinear(recipe->source);
    plan.type = core::GgmlType::kBF16;
    plan.ne = {lin.in_features, lin.out_features};
  } else {
    const auto* t = checkpoint_.Find(recipe->source);
    if (!t || !t->FloatType())
      return fail("missing or non-floating tensor " + recipe->source);
    switch (recipe->kind) {
      case Kind::kBf16Copy:
      case Kind::kF16ToBf16:
        if (t->shape.size() != 2)
          return fail("expected a matrix");
        plan.type = core::GgmlType::kBF16;
        plan.ne = {static_cast<std::uint64_t>(t->shape[1]),
                   static_cast<std::uint64_t>(t->shape[0])};
        break;
      case Kind::kConv:
        if (t->shape.size() != 3 || t->shape[1] != 1)
          return fail("conv shape");
        plan.type = core::GgmlType::kF32;
        plan.ne = {static_cast<std::uint64_t>(t->shape[2]),
                   static_cast<std::uint64_t>(t->shape[0])};
        break;
      default:
        if (t->shape.size() != 1)
          return fail("expected a vector");
        plan.type = core::GgmlType::kF32;
        plan.ne = {static_cast<std::uint64_t>(t->shape[0])};
        break;
    }
    if (recipe->kind == Kind::kBf16Copy &&
        t->dtype != quant::exl3::DType::kBF16)
      return fail("expected BF16");
  }
  if (!AcceptsWidth(recipe->in_order, plan.ne.front(), geometry_) ||
      !AcceptsWidth(recipe->out_order, plan.ne.back(), geometry_))
    return fail("incompatible channel count for head reordering");
  std::size_t elements = 1;
  for (const auto d : plan.ne)
    elements *= d;
  plan.bytes = elements * ElementBytes(plan.type);
  return plan;
}

void Source::Produce(const TensorPlan& plan, std::span<std::uint8_t> out,
                     int threads) const {
  if (out.size() != plan.bytes) {
    throw std::invalid_argument(plan.gguf_name + ": output size");
  }
  const auto recipe = RecipeFor(plan.gguf_name, geometry_, checkpoint_);
  const auto& g = geometry_;
  if (recipe->kind == Kind::kLinear) {
    const auto lin = checkpoint_.GetLinear(recipe->source);
    exl3::MaterializeLinearBf16(
        lin, reinterpret_cast<std::uint16_t*>(out.data()), threads,
        Permutation(recipe->in_order, lin.in_features, geometry_),
        Permutation(recipe->out_order, lin.out_features, geometry_));
    return;
  }
  const auto& t = *checkpoint_.Find(recipe->source);
  auto* f32 = reinterpret_cast<float*>(out.data());
  auto* u16 = reinterpret_cast<std::uint16_t*>(out.data());
  switch (recipe->kind) {
    case Kind::kBf16Copy:
      std::memcpy(out.data(), t.data, plan.bytes);
      break;
    case Kind::kF16ToBf16: {
      const auto rows = static_cast<std::size_t>(t.shape[0]);
      const auto cols = static_cast<std::size_t>(t.shape[1]);
      for (std::size_t r = 0; r < rows; ++r) {
        const auto d = Destination(recipe->out_order, r, rows, g);
        for (std::size_t c = 0; c < cols; ++c) {
          u16[d * cols + c] =
              quant::FloatToBf16RneQuietNan(t.Value(r * cols + c));
        }
      }
      break;
    }
    case Kind::kNormPlusOne:
      for (std::size_t i = 0; i < plan.ne[0]; ++i) {
        f32[i] = t.Value(i) + 1.0f;
      }
      break;
    case Kind::kToF32: {
      const auto size = static_cast<std::size_t>(plan.ne[0]);
      for (std::size_t i = 0; i < size; ++i) {
        f32[Destination(recipe->out_order, i, size, g)] = t.Value(i);
      }
      break;
    }
    case Kind::kNegExp: {
      const auto size = static_cast<std::size_t>(plan.ne[0]);
      for (std::size_t i = 0; i < size; ++i) {
        f32[Destination(recipe->out_order, i, size, g)] = -std::exp(t.Value(i));
      }
      break;
    }
    case Kind::kConv: {
      const auto channels = static_cast<std::size_t>(t.shape[0]);
      const auto kernel = static_cast<std::size_t>(t.shape[2]);
      for (std::size_t c = 0; c < channels; ++c) {
        const auto d = Destination(recipe->out_order, c, channels, g);
        for (std::size_t j = 0; j < kernel; ++j) {
          f32[d * kernel + j] = t.Value(c * kernel + j);
        }
      }
      break;
    }
    case Kind::kLinear:
      break;
  }
}

// ---------------------------------------------------------------- X2a

std::vector<std::string> TargetTensorNames(
    const models::qwen::ModelConfig& config) {
  std::vector<std::string> names = {"token_embd.weight", "output_norm.weight",
                                    "output.weight"};
  for (std::uint32_t i = 0; i < config.num_layers; ++i) {
    const std::string p = "blk." + std::to_string(i) + ".";
    qwen::VisitLayerWeights(
        config, !config.Decoder().Recurrent(i),
        [&](const qwen::LayerWeight& field) {
          // The native checkpoint recipe uses the long post-attention name.
          names.push_back(
              p + std::string(field.member == &QwenLayerWeights::ffn_norm
                                  ? "post_attention_norm.weight"
                                  : *field.names.begin()));
        });
  }
  return names;
}

bool Source::IsProjection(std::string_view gguf_name) const {
  const auto recipe = RecipeFor(gguf_name, geometry_, checkpoint_);
  return recipe && recipe->kind == Kind::kLinear;
}

exl3::OwnedLinear Source::PrepareLinear(std::string_view gguf_name) const {
  const auto recipe = RecipeFor(gguf_name, geometry_, checkpoint_);
  if (!recipe || recipe->kind != Kind::kLinear) {
    throw std::runtime_error(std::string(gguf_name) +
                             " is not a compressed projection");
  }
  const auto lin = checkpoint_.GetLinear(recipe->source);
  const std::size_t k = lin.in_features, n = lin.out_features;
  if (lin.bias || k > UINT32_MAX || n > UINT32_MAX ||
      !AcceptsWidth(recipe->in_order, k, geometry_) ||
      !AcceptsWidth(recipe->out_order, n, geometry_))
    throw std::invalid_argument(std::string(gguf_name) +
                                ": incompatible projection shape or bias");
  return exl3::CopyPermutedLinear(lin,
                                  Permutation(recipe->in_order, k, geometry_),
                                  Permutation(recipe->out_order, n, geometry_));
}

std::optional<LoadedExl3> LoadFromDirectory(const core::GgufReader& metadata,
                                            std::string* error, int threads) {
  const auto directory = metadata.GetMetadataString(exl3::kCheckpointKey);
  auto fail = [&](const std::string& why) -> std::optional<LoadedExl3> {
    if (error != nullptr)
      *error =
          "native pack " + std::string(directory.value_or("")) + ": " + why;
    return std::nullopt;
  };
  try {
    if (!directory || exl3::ClassifyCheckpoint(metadata) !=
                          exl3::CheckpointSource::kNativePack)
      return fail("metadata is not from a native native pack directory");
    // The checkpoint must be the one the metadata was built from.
    qwen::ValidateNativeSources(metadata);
    std::string why;
    const auto geometry = GeometryFromGguf(metadata, &why);
    if (!geometry)
      return fail(why);
    const auto config = models::qwen::ExtractModelConfig(metadata, &why);
    if (!config)
      return fail(why);
    const auto checkpoint =
        quant::exl3::Checkpoint::Open(std::filesystem::path(*directory));
    const Source source(checkpoint, *geometry);
    const auto names = TargetTensorNames(*config);

    std::vector<TensorPlan> plain;
    std::vector<core::GgufTensorInfo> descriptors;
    for (const auto& name : names) {
      if (source.IsProjection(name))
        continue;
      auto plan = source.Plan(name, &why);
      if (!plan)
        return fail(why);
      descriptors.push_back({name, plan->ne, plan->type});
      plain.push_back(std::move(*plan));
    }
    std::shared_ptr<const core::GgufReader> reader =
        core::GgufReader::FromTensors(
            metadata, std::move(descriptors),
            [&](std::size_t i, std::span<std::uint8_t> out) {
              source.Produce(plain[i], out, threads);
            });

    auto storage = std::make_shared<exl3::OwnedWeightStorage>();
    const auto projections = names.size() - plain.size();
    storage->host.reserve(projections);  // views must not move
    std::vector<std::pair<std::string, QwenTensorRef>> refs;
    LoadedExl3 loaded;
    for (const auto& name : names) {
      if (!source.IsProjection(name))
        continue;
      storage->host.push_back(source.PrepareLinear(name));
      auto& h = storage->host.back();
      QwenTensorRef ref;
      ref.data = h.trellis.data();
      ref.num_elements = static_cast<std::size_t>(h.view.k) * h.view.n;
      ref.exl3 = &h.view;
      refs.emplace_back(name, ref);
      loaded.projection_bytes +=
          h.trellis.size() * 2 + h.suh.size() * 2 + h.svh.size() * 2;
    }
    auto weights = QwenModelWeights::LoadFromGguf(*reader, &why, &refs);
    if (!weights)
      return fail(why);
    weights->config.generation_vocab_size = qwen::NativeGenerationVocabSize(
        metadata, weights->config.vocab_size, true);
    weights->exl3_storage = storage;
    qwen::ValidateNativeSources(metadata);
    loaded.image_bytes = reader->GetSize();
    loaded.reader = std::move(reader);
    loaded.weights = std::move(*weights);
    return loaded;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

}  // namespace gufo::models::qwen_exl3
