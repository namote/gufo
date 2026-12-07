#include "src/models/qwen4exp/exl3_weights.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>

#include "src/core/mapped_safetensors.hpp"
#include "src/core/quant/exl3/coverage.hpp"
#include "src/core/quant/exl3/layout.hpp"
#include "src/core/quant/exl3/packed_sidecar.hpp"
#include "src/families/qwen/native_pack.hpp"
#include "src/models/qwen4exp/weight_map.hpp"

namespace gufo::models::qwen4exp {
namespace {
namespace ex = quant::exl3;

[[noreturn]] void Fail(const std::string& message) {
  throw std::runtime_error("qwen4exp EXL3: " + message);
}

struct Binder {
  Exl3Storage& storage;
  const Config& c;

  std::string_view Name(const std::string& name) {
    storage.names.push_back(name);
    return storage.names.back();
  }

  TensorRef Plain(const std::string& name, std::uint32_t cols,
                  std::uint32_t rows = 1, bool f32 = false,
                  bool plus_one = false, bool neg_exp = false,
                  bool v_order = false, bool qkv_order = false) {
    const auto* t = storage.checkpoint->Find(name);
    const bool owned = t == nullptr && storage.supplementary.contains(name);
    if (owned)
      t = &storage.supplementary.at(name);
    if (t == nullptr || t->Elements() != std::int64_t{cols} * rows ||
        t->shape.empty() ||
        (rows > 1 &&
         (t->shape[0] != rows || (cols > 1 && t->shape.back() != cols))) ||
        !t->FloatType())
      Fail("invalid unquantized operand " + name);
    TensorRef ref;
    ref.data = t->data;
    ref.cols = cols;
    ref.rows = rows;
    ref.type = *t->FloatType();
    ref.shard = t->shard;
    ref.file_offset = t->file_offset;
    ref.name = Name(name);
    ref.safetensors = !owned;
    ref.memory_owned = owned;
    if (!f32 && !v_order && !qkv_order)
      return ref;
    storage.converted.emplace_back(std::size_t{cols} * rows * 4);
    auto* out = storage.converted.back().data();
    const auto qk = 2 * c.SsmKeyDim();
    for (std::uint32_t r = 0; r < rows; ++r) {
      const auto dest =
          qkv_order && r >= qk
              ? qk + Exl3VHeadDestination(r - qk, c.ssm_head_dim, c)
          : v_order ? Exl3VHeadDestination(r, 1, c)
                    : r;
      for (std::uint32_t col = 0; col < cols; ++col) {
        const auto i = std::size_t{r} * cols + col;
        float value = t->Value(i);
        if (plus_one)
          value += 1.0F;
        if (neg_exp)
          value = -std::exp(value);
        std::memcpy(out + (std::size_t{dest} * cols + col) * 4, &value, 4);
      }
    }
    ref.data = out;
    ref.type = core::GgmlType::kF32;
    ref.memory_owned = true;
    return ref;
  }

  TensorRef Linear(const std::string& module, std::uint32_t k, std::uint32_t n,
                   std::uint32_t experts = 1, bool input_v = false,
                   bool output_v = false, bool qkv_v = false) {
    auto ref = BindExl3LinearBank(storage, module, k, n, experts);
    for (auto& host : storage.linears.back()) {
      const auto blocks = [&](std::uint32_t width, bool v, bool qkv) {
        std::vector<std::uint32_t> permutation;
        if (!v && !qkv)
          return permutation;
        permutation.resize(width / 128);
        const auto qk = 2 * c.SsmKeyDim();
        for (std::uint32_t i = 0; i < width; i += 128) {
          const auto dest = qkv && i >= qk ? qk + Exl3VHeadDestination(
                                                      i - qk, c.ssm_head_dim, c)
                            : v ? Exl3VHeadDestination(i, c.ssm_head_dim, c)
                                : i;
          permutation[i / 128] = dest / 128;
        }
        return permutation;
      };
      host.input_blocks = blocks(k, input_v, false);
      host.output_blocks = blocks(n, output_v, qkv_v);
    }
    return ref;
  }

  HcMixer Mixer(const std::string& prefix, bool inject) {
    HcMixer m;
    m.norm = Plain(prefix + "hc_norm.weight", c.HcDim(), 1, true, true);
    m.down = Plain(prefix + "input_mix_weight_down.weight", c.HcDim(),
                   c.hc_low_rank);
    m.up =
        Plain(prefix + "input_mix_weight_up.weight", c.hc_low_rank, c.HcDim());
    if (storage.hc_q8) {
      const auto calibrated = [&](const TensorRef& original) {
        const auto* tensor = storage.hc_q8->Find(original.name);
        if (!tensor)
          Fail("missing calibrated HC " + std::string(original.name));
        auto ref = original;
        ref.data = tensor->data;
        ref.type = kHcSidecarFormat;
        ref.safetensors = false;
        // A separate immutable mapping owns this buffer; it is not a shard
        // offset inside the original model's upload stager.
        ref.memory_owned = true;
        return ref;
      };
      m.down_q8 = calibrated(m.down);
      m.up_q8 = calibrated(m.up);
    }
    if (inject)
      m.inject = Plain(prefix + "block_inject_weight.weight", c.HcDim(),
                       c.hc_count, true);
    return m;
  }

  LayerWeights Layer(std::uint32_t index, bool mtp) {
    const auto p =
        mtp ? std::string("mtp.layers.0.")
            : "model.language_model.layers." + std::to_string(index) + ".";
    LayerWeights l;
    l.linear = !mtp && c.IsLinearLayer(index);
    VisitLayerFields(
        c, l.linear, !mtp && c.IsPleLayer(index), mtp,
        [&](const LayerField& f) {
          const auto name = std::string_view(f.native).starts_with("mtp.")
                                ? std::string(f.native)
                                : p + f.native;
          auto& ref = l.*f.member;
          using N = NativeLayout;
          switch (f.layout) {
            case N::kProjection:
            case N::kInputVProjection:
              ref = Linear(name, f.cols, f.rows, f.experts,
                           f.layout == N::kInputVProjection);
              break;
            case N::kPlain:
            case N::kWiden:
            case N::kNormPlusOne:
            case N::kQkvConv:
              ref = Plain(name, f.cols, f.rows, f.layout != N::kPlain,
                          f.layout == N::kNormPlusOne, false, false,
                          f.layout == N::kQkvConv);
              break;
            case N::kVHeads:
            case N::kNegExpVHeads:
              ref = Plain(name, 1, f.cols, true, false,
                          f.layout == N::kNegExpVHeads, true);
              break;
          }
        });
    l.hc_attn = Mixer(p + "attn_hyper_connection.", true);
    l.hc_ffn = Mixer(p + "mlp_hyper_connection.", true);
    if (l.linear) {
      const auto a = p + "linear_attn.";
      l.ssm_qkv = Linear(a + "in_proj_qkv", c.hidden_size, c.SsmConvChannels(),
                         1, false, false, true);
      l.ssm_gate = Linear(a + "in_proj_z", c.hidden_size, c.SsmValueDim(), 1,
                          false, true);
      l.ssm_alpha = Plain(a + "in_proj_a.weight", c.hidden_size,
                          c.ssm_num_v_heads, true, false, false, true);
      l.ssm_beta = Plain(a + "in_proj_b.weight", c.hidden_size,
                         c.ssm_num_v_heads, true, false, false, true);
    } else {
      const auto a = p + "self_attn.";
      l.indexer_q = Linear(a + "indexer.index_qk_proj", c.hidden_size,
                           (c.indexer_heads + 1) * c.indexer_head_dim);
      l.indexer_k = l.indexer_q;
      l.indexer_q.rows = c.indexer_heads * c.indexer_head_dim;
      l.indexer_k.rows = c.indexer_head_dim;
      l.indexer_k.output_begin = l.indexer_q.rows;
    }
    if (mtp) {
      l.nextn_fc_embedding =
          Linear("mtp.fc_embedding", c.hidden_size, c.hidden_size);
      l.nextn_fc_hidden = Linear("mtp.fc_hidden", c.hidden_size, c.hidden_size);
      l.nextn_head = Mixer("mtp.hyper_connection_mixer.", false);
    }
    return l;
  }
};

std::shared_ptr<Exl3Storage> Open(const std::filesystem::path& path,
                                  const core::GgufReader& metadata, Config& c,
                                  bool mtp) {
  if (!metadata.GetMetadataBool(quant::exl3::kNativeKey).value_or(false))
    Fail("EXL3 metadata sidecars are not supported; pass the pack directory");
  const auto rows =
      metadata.GetMetadataStringArray("tokenizer.ggml.tokens").size();
  c.generation_vocab_size =
      qwen::NativeGenerationVocabSize(metadata, rows, false);
  c.vocab_size = static_cast<std::uint32_t>(rows);
  auto storage = std::make_shared<Exl3Storage>();
  storage->checkpoint =
      std::make_shared<ex::Checkpoint>(ex::Checkpoint::Open(path));
  if (mtp) {
    std::filesystem::path patch =
        path / "mtp_hyper_connection_mixer_patch.safetensors";
    if (!std::filesystem::is_regular_file(patch))
      patch.clear();
    PrepareExl3MtpMixer(*storage, c, patch);
  }
  return storage;
}

}  // namespace

TensorRef BindExl3LinearBank(Exl3Storage& storage, const std::string& module,
                             std::uint32_t k, std::uint32_t n,
                             std::uint32_t experts) {
  if (experts == 0 || (experts > 1 && module.find("{}") == std::string::npos))
    Fail("invalid expert bank " + module);
  // Commit storage only after the entire bank has validated.
  std::vector<Exl3HostLinear> bank;
  bank.reserve(experts);
  for (std::uint32_t e = 0; e < experts; ++e) {
    auto name = module;
    if (name.find("{}") != std::string::npos)
      name.replace(name.find("{}"), 2, std::to_string(e));
    const auto lin = storage.checkpoint->GetLinear(name, k, n, false);
    if (!bank.empty() && (lin.rate != bank.front().view.rate ||
                          lin.codebook != bank.front().view.codebook))
      Fail("mixed expert formats in bank " + module + " at " + name);
    const auto* trellis = storage.checkpoint->Find(name + ".trellis");
    const auto* suh = storage.checkpoint->Find(name + ".suh");
    const auto* svh = storage.checkpoint->Find(name + ".svh");
    if (suh->shard != trellis->shard || svh->shard != trellis->shard)
      Fail("projection quartet spans shards: " + name);
    Exl3HostLinear host;
    host.view = {lin.trellis, lin.suh, lin.svh, k, n, lin.rate, lin.codebook};
    host.shard = trellis->shard;
    host.trellis_offset = trellis->file_offset;
    host.suh_offset = suh->file_offset;
    host.svh_offset = svh->file_offset;
    bank.push_back(std::move(host));
  }
  storage.linears.push_back(std::move(bank));
  storage.names.push_back(module);
  TensorRef ref;
  ref.data = storage.linears.back().front().view.trellis;
  ref.cols = k;
  ref.rows = n;
  ref.experts = experts;
  ref.name = storage.names.back();
  ref.exl3 = storage.linears.back();
  return ref;
}

void PrepareExl3MtpMixer(Exl3Storage& storage, const Config& c,
                         const std::filesystem::path& patch) {
  const std::string prefix = "mtp.hyper_connection_mixer.";
  const auto width = static_cast<std::int64_t>(c.HcDim());
  const std::map<std::string, std::vector<std::int64_t>> shapes{
      {prefix + "hc_norm.weight", {width}},
      {prefix + "input_mix_weight_down.weight", {c.hc_low_rank, width}},
      {prefix + "input_mix_weight_up.weight", {width, c.hc_low_rank}}};
  if (!patch.empty()) {
    const auto file = core::MappedSafetensors::Open(
        patch, platform::MapHint::kNone, 64U << 20);
    const auto& reader = file.reader;
    for (const auto& [name, entry] : reader.header.members()) {
      if (name == "__metadata__")
        continue;
      const auto expected = shapes.find(name);
      if (expected == shapes.end())
        Fail("unexpected tensor in MTP mixer patch " + name);
      ex::Tensor tensor;
      const auto layout = core::SafetensorsReader::Decode(
          entry, [](const auto& number) { return number.as_size(SIZE_MAX); });
      if (!layout)
        Fail("invalid MTP mixer patch tensor " + name);
      tensor.dtype_name = layout->dtype;
      const unsigned element = tensor.dtype_name == "F32" ? 4 : 2;
      tensor.dtype = tensor.dtype_name == "F16"    ? ex::DType::kF16
                     : tensor.dtype_name == "BF16" ? ex::DType::kBF16
                     : tensor.dtype_name == "F32"  ? ex::DType::kF32
                                                   : ex::DType::kOther;
      if (tensor.dtype == ex::DType::kOther ||
          layout->shape.size() != expected->second.size())
        Fail("invalid MTP mixer patch tensor " + name);
      if (!std::equal(layout->shape.begin(), layout->shape.end(),
                      expected->second.begin()))
        Fail("MTP mixer patch geometry mismatch " + name);
      tensor.shape = expected->second;
      if (layout->begin == SIZE_MAX || layout->end == SIZE_MAX)
        Fail("invalid MTP mixer patch offset " + name);
      if (!layout->InBounds(reader.payload_size) ||
          !layout->MatchesBytes(element))
        Fail("MTP mixer patch payload mismatch " + name);
      tensor.bytes = layout->end - layout->begin;
      const auto* bytes =
          reinterpret_cast<const std::uint8_t*>(file.Payload()) + layout->begin;
      if (const auto* existing = storage.checkpoint->Find(name)) {
        if (existing->dtype != tensor.dtype ||
            existing->shape != tensor.shape ||
            existing->bytes != tensor.bytes ||
            std::memcmp(existing->data, bytes, tensor.bytes) != 0)
          Fail("in-shard MTP mixer differs from patch " + name);
      } else {
        storage.converted.emplace_back(bytes, bytes + tensor.bytes);
        tensor.data = storage.converted.back().data();
        storage.supplementary.insert_or_assign(name, std::move(tensor));
      }
    }
  }
  for (const auto& [name, shape] : shapes) {
    const auto* tensor = storage.checkpoint->Find(name);
    if (tensor == nullptr && storage.supplementary.contains(name))
      tensor = &storage.supplementary.at(name);
    if (tensor == nullptr || tensor->shape != shape || !tensor->FloatType())
      Fail("missing/invalid MTP mixer operand " + name);
  }
}

std::uint32_t Exl3VHeadDestination(std::uint32_t index, std::uint32_t dim,
                                   const Config& c) {
  return static_cast<std::uint32_t>(
      ex::TiledVHeadIndex(index, dim, c.ssm_num_k_heads, c.ssm_num_v_heads));
}

void PrepareExl3HcQ8(Exl3Storage& storage, const Config& config,
                     const std::filesystem::path& model) {
  std::vector<quant::exl3::SidecarMatrix> matrices;
  const auto add = [&](const std::string& prefix) {
    matrices.push_back({prefix + ".input_mix_weight_down.weight",
                        config.hc_low_rank, config.HcDim()});
    matrices.push_back({prefix + ".input_mix_weight_up.weight", config.HcDim(),
                        config.hc_low_rank});
  };
  for (std::uint32_t i = 0; i < config.num_layers; ++i) {
    const auto prefix = "model.language_model.layers." + std::to_string(i);
    add(prefix + ".attn_hyper_connection");
    add(prefix + ".mlp_hyper_connection");
  }
  add("model.language_model.hyper_connection_mixer");
  if (config.nextn_layers) {
    add("mtp.layers.0.attn_hyper_connection");
    add("mtp.layers.0.mlp_hyper_connection");
    add("mtp.hyper_connection_mixer");
  }
  storage.hc_q8 = quant::exl3::OpenPackedSidecar(
      model, "hc_q8", "gufo.flash-next.hc-q8.v1", storage.checkpoint.get(),
      matrices, kHcSidecarFormat);
}

void ApplyExl3HcMode(Exl3Storage& storage, const Config& config,
                     const std::filesystem::path& model, HcMode mode) {
  storage.hc_q8.reset();
  if (!HcModeSpecFor(mode).sidecar)
    return;
  // Never fall back to another mode: an absent or invalid sidecar fails.
  try {
    PrepareExl3HcQ8(storage, config, model);
  } catch (const std::exception& error) {
    storage.hc_q8.reset();
    throw std::runtime_error(std::string("--hc-mode q8-calibrated: ") +
                             error.what());
  }
  if (!storage.hc_q8)
    Fail(
        "--hc-mode q8-calibrated requires the calibrated sidecar hc_q8/ and "
        "hc_q8.json in " +
        model.string());
}

namespace {
// One startup line per load naming the projections no fast kernel takes.
void LogKernelCoverage(std::string_view model, const Exl3Storage& storage) {
  std::vector<const ex::DeviceLinear*> views;
  for (const auto& bank : storage.linears)
    for (const auto& host : bank)
      views.push_back(&host.view);
  ex::LogReferencePath(model, views);
}
}  // namespace

std::optional<ModelWeights> LoadExl3Model(const std::filesystem::path& path,
                                          const core::GgufReader& metadata,
                                          HcMode hc_mode, std::string* error) {
  try {
    ModelWeights w;
    auto config = Config::FromGguf(metadata, true, error);
    if (!config)
      return std::nullopt;
    w.config = *config;
    w.exl3_storage = Open(path, metadata, w.config, false);
    auto& storage = *w.exl3_storage;
    ApplyExl3HcMode(storage, w.config, path, hc_mode);
    w.hc_mode = hc_mode;
    Binder b{storage, w.config};
    w.token_embd = b.Plain("model.language_model.embed_tokens.weight",
                           w.config.hidden_size, w.config.vocab_size);
    if (w.token_embd.type != core::GgmlType::kBF16)
      Fail("embedding must remain BF16");
    w.output = b.Linear("lm_head", w.config.hidden_size, w.config.vocab_size);
    w.hc_head = b.Mixer("model.language_model.hyper_connection_mixer.", false);
    for (std::uint32_t i = 0; i < w.config.num_layers; ++i)
      w.layers.push_back(b.Layer(i, false));
    // Log value kept from the package's old name: the event line is
    // user-visible and may be read by log scrapers.
    LogKernelCoverage("qwen38_flash_next", storage);
    return w;
  } catch (const std::exception& e) {
    if (error)
      *error = e.what();
    return std::nullopt;
  }
}

std::optional<MtpWeights> LoadExl3Mtp(const std::filesystem::path& path,
                                      const core::GgufReader& metadata,
                                      const ModelWeights& trunk,
                                      std::string* error) {
  try {
    MtpWeights w;
    auto config = Config::FromGguf(metadata, false, error);
    if (!config)
      return std::nullopt;
    if (!config->MtpMatches(trunk.config) || !trunk.exl3_storage)
      Fail("MTP EXL3 metadata does not match trunk");
    w.config = *config;
    w.exl3_storage = Open(path, metadata, w.config, true);
    const auto source = trunk.exl3_storage->checkpoint->GetMappedRegions();
    const auto draft = w.exl3_storage->checkpoint->GetMappedRegions();
    if (source.size() != draft.size())
      Fail("native MTP must use the trunk pack");
    for (std::size_t i = 0; i < source.size(); ++i)
      if (!std::filesystem::equivalent(source[i].source_path,
                                       draft[i].source_path))
        Fail("native MTP must use the trunk pack");
    w.exl3_storage->hc_q8 = trunk.exl3_storage->hc_q8;
    Binder b{*w.exl3_storage, w.config};
    w.block = b.Layer(0, true);
    // Old package name kept on purpose (see the trunk call above).
    LogKernelCoverage("qwen38_flash_next_mtp", *w.exl3_storage);
    return w;
  } catch (const std::exception& e) {
    if (error)
      *error = e.what();
    return std::nullopt;
  }
}

void Exl3MatVec(const Exl3HostLinear& host, std::span<const float> x,
                std::span<float> y, bool decode_storage) {
  ex::GemvReference(host.view, host.input_blocks, host.output_blocks, x, y,
                    decode_storage);
}

}  // namespace gufo::models::qwen4exp
