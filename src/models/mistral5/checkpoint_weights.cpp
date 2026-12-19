#include "src/models/mistral5/checkpoint_weights.hpp"

#include <algorithm>
#include <cstring>
#include <map>
#include <stdexcept>
#include <tuple>

#include "src/core/quant/host_convert.hpp"
#include "src/models/mistral5/native_checkpoint.hpp"
#include "src/models/mistral5/weight_map.hpp"

namespace gufo::models::mistral5 {
namespace {

using core::weights::DType;

using Key = std::tuple<Scope, std::uint32_t, Tensor, Part, std::uint32_t>;

// Resolves weight-map entries to mapped bytes.
class Binder {
public:
  Binder(const Config& config, const core::weights::IndexedTensors& tensors,
         const std::vector<core::MappedSafetensors>& shards)
      : tensors_(tensors), shards_(shards) {
    for (auto& spec : WeightMap(config))
      specs_.emplace(
          Key{spec.scope, spec.index, spec.field, spec.part, spec.expert},
          std::move(spec.tensor.name));
  }

  bool Has(Scope scope, std::uint32_t index, Tensor field,
           Part part = Part::kWeight, std::uint32_t expert = 0) const {
    return specs_.contains(Key{scope, index, field, part, expert});
  }

  const core::weights::IndexedTensor& Entry(Scope scope, std::uint32_t index,
                                            Tensor field, Part part,
                                            std::uint32_t expert) const {
    const auto it = specs_.find(Key{scope, index, field, part, expert});
    if (it == specs_.end())
      throw std::logic_error("Mistral 5: tensor missing from the weight map");
    return tensors_.tensors.at(it->second);
  }

  const std::byte* Data(const core::weights::IndexedTensor& t) const {
    return shards_[t.file].Payload() + t.begin;
  }

  Linear Matrix(Scope scope, std::uint32_t index, Tensor field,
                std::uint32_t expert = 0) const {
    const auto& t = Entry(scope, index, field, Part::kWeight, expert);
    Linear m{t.dtype, t.shape.at(0), t.shape.at(1), Data(t), nullptr, nullptr};
    // A patch filter is [out, channels, patch height, patch width].
    for (std::size_t i = 2; i < t.shape.size(); ++i)
      m.cols *= t.shape[i];
    if (Has(scope, index, field, Part::kQscale, expert))
      m.qscale = Data(Entry(scope, index, field, Part::kQscale, expert));
    if (Has(scope, index, field, Part::kBlockScale, expert)) {
      m.block_scale =
          Data(Entry(scope, index, field, Part::kBlockScale, expert));
      m.cols *= 2;  // two e2m1 values per byte
    }
    return m;
  }

  // A small tensor decoded to floats (any shape, row-major).
  std::vector<float> Floats(Scope scope, std::uint32_t index, Tensor field,
                            Part part = Part::kWeight) const {
    const auto& t = Entry(scope, index, field, part, 0);
    std::uint64_t count = 1;
    for (const auto d : t.shape)
      count *= d;
    std::vector<float> out(count);
    const std::byte* data = Data(t);
    if (t.dtype == DType::kF32) {
      std::memcpy(out.data(), data, count * sizeof(float));
    } else if (t.dtype == DType::kBF16) {
      for (std::uint64_t i = 0; i < count; ++i) {
        std::uint16_t bits = 0;
        std::memcpy(&bits, data + i * 2, 2);
        out[i] = quant::Bf16ToFloat(bits);
      }
    } else {
      throw std::runtime_error(
          "Mistral 5: small tensor is neither BF16 nor F32");
    }
    return out;
  }

  Connection Connect(std::uint32_t b, bool ffn) const {
    return {
        Floats(Scope::kBlock, b, ffn ? Tensor::kFfnNorm : Tensor::kMixerNorm),
        Floats(Scope::kBlock, b, ffn ? Tensor::kFfnRead : Tensor::kMixerRead),
        Floats(Scope::kBlock, b, ffn ? Tensor::kFfnWrite : Tensor::kMixerWrite),
        Floats(Scope::kBlock, b,
               ffn ? Tensor::kFfnRetention : Tensor::kMixerRetention)};
  }

  GdpWeights Gdp(std::uint32_t b) const {
    const auto s = Scope::kBlock;
    GdpWeights g{
        Matrix(s, b, Tensor::kGdpQ),     Matrix(s, b, Tensor::kGdpK),
        Matrix(s, b, Tensor::kGdpV),     Matrix(s, b, Tensor::kGdpGate),
        Matrix(s, b, Tensor::kGdpDecay), Matrix(s, b, Tensor::kGdpBeta),
        Matrix(s, b, Tensor::kGdpOut),   {},
        Floats(s, b, Tensor::kGdpALog),  Floats(s, b, Tensor::kGdpDtBias),
        Floats(s, b, Tensor::kGdpNorm)};
    for (const auto field :
         {Tensor::kGdpQConv, Tensor::kGdpKConv, Tensor::kGdpVConv}) {
      const auto conv = Floats(s, b, field);
      g.conv.insert(g.conv.end(), conv.begin(), conv.end());
    }
    return g;
  }

  AttentionWeights Attention(Scope s, std::uint32_t i) const {
    return {Matrix(s, i, Tensor::kAttentionQ),
            Matrix(s, i, Tensor::kAttentionK),
            Matrix(s, i, Tensor::kAttentionV),
            Matrix(s, i, Tensor::kAttentionOut),
            Matrix(s, i, Tensor::kIndexerQ),
            Matrix(s, i, Tensor::kIndexerK),
            Matrix(s, i, Tensor::kIndexerHeadWeights),
            Floats(s, i, Tensor::kIndexerQNorm),
            Floats(s, i, Tensor::kIndexerQNorm, Part::kBias),
            Floats(s, i, Tensor::kIndexerKNorm),
            Floats(s, i, Tensor::kIndexerKNorm, Part::kBias)};
  }

  MoeWeights Moe(Scope s, std::uint32_t i, std::uint32_t experts) const {
    MoeWeights m{Floats(s, i, Tensor::kShortcutNorm),
                 Floats(s, i, Tensor::kRouterBias),
                 Floats(s, i, Tensor::kLatentNorm),
                 Matrix(s, i, Tensor::kRouter),
                 Matrix(s, i, Tensor::kLatentDown),
                 Matrix(s, i, Tensor::kLatentUp),
                 Matrix(s, i, Tensor::kSharedUp),
                 Matrix(s, i, Tensor::kSharedDown),
                 {},
                 {}};
    for (std::uint32_t e = 0; e < experts; ++e) {
      m.expert_up.push_back(Matrix(s, i, Tensor::kExpertUp, e));
      m.expert_down.push_back(Matrix(s, i, Tensor::kExpertDown, e));
    }
    return m;
  }

private:
  const core::weights::IndexedTensors& tensors_;
  const std::vector<core::MappedSafetensors>& shards_;
  std::map<Key, std::string> specs_;
};

}  // namespace

bool CheckpointComplete(const std::filesystem::path& directory,
                        std::string* why) {
  const auto tensors = core::weights::IndexedTensors::Read(directory / kIndex);
  std::vector<std::uint64_t> need(tensors.files.size());
  for (const auto& [name, t] : tensors.tensors)
    need[t.file] = std::max(need[t.file], t.end);
  for (std::size_t f = 0; f < tensors.files.size(); ++f) {
    const auto header = core::weights::ReadSafetensorsHeader(tensors.files[f]);
    const auto size = std::filesystem::file_size(tensors.files[f]);
    if (size < header.payload_offset + need[f]) {
      if (why)
        *why = tensors.files[f].filename().string() + " holds " +
               std::to_string(size) + " of " +
               std::to_string(header.payload_offset + need[f]) + " bytes";
      return false;
    }
  }
  return true;
}

std::unique_ptr<CheckpointWeights> CheckpointWeights::Open(
    const std::filesystem::path& directory) {
  const auto checkpoint = NativeCheckpoint::Open(directory);
  std::string why;
  if (!CheckpointComplete(directory, &why))
    throw std::runtime_error("Mistral 5 checkpoint is incomplete: " + why);
  auto w = std::make_unique<CheckpointWeights>();
  w->config = Config::Parse(checkpoint.params());
  const auto tensors = checkpoint.Tensors();
  if (const auto problems = CheckWeights(w->config, tensors); !problems.empty())
    throw std::runtime_error("Mistral 5 checkpoint does not match: " +
                             problems.front());
  for (const auto& file : tensors.files) {
    auto shard = core::MappedSafetensors::Open(file);
    for (const auto& [name, t] : tensors.tensors)
      if (tensors.files[t.file] == file && t.end > shard.reader.payload_size)
        throw std::runtime_error(name + " lies past the payload of " +
                                 file.string());
    w->shards_.push_back(std::move(shard));
  }
  const Binder bind(w->config, tensors, w->shards_);
  const auto& c = w->config;
  w->embedding = bind.Matrix(Scope::kModel, 0, Tensor::kTokenEmbedding);
  w->output = bind.Matrix(Scope::kModel, 0, Tensor::kOutput);
  w->final_norm = bind.Floats(Scope::kModel, 0, Tensor::kFinalNorm);
  w->readout = bind.Floats(Scope::kModel, 0, Tensor::kReadout);
  for (std::uint32_t b = 0; b < c.blocks.size(); ++b) {
    const auto& block = c.blocks[b];
    BlockWeights bw;
    bw.mixer = bind.Connect(b, false);
    if (block.kind.mixer.recurrent)
      bw.gdp = bind.Gdp(b);
    else
      bw.attention = bind.Attention(Scope::kBlock, b);
    if (block.kind.feed != FeedForward::None)
      bw.ffn = bind.Connect(b, true);
    if (block.kind.feed == FeedForward::Dense) {
      bw.dense_up = bind.Matrix(Scope::kBlock, b, Tensor::kDenseUp);
      bw.dense_down = bind.Matrix(Scope::kBlock, b, Tensor::kDenseDown);
    } else if (block.kind.feed == FeedForward::Experts) {
      bw.shortcut_read = bind.Floats(Scope::kBlock, b, Tensor::kShortcutRead);
      bw.moe = bind.Moe(Scope::kBlock, b, c.moe.experts);
    }
    w->blocks.push_back(std::move(bw));
  }
  if (c.mtp) {
    auto m = std::make_unique<MtpWeights>();
    m->input = bind.Matrix(Scope::kMtp, 0, Tensor::kMtpInput);
    m->norm = bind.Floats(Scope::kMtp, 0, Tensor::kMtpNorm);
    m->norm_embedding = bind.Floats(Scope::kMtp, 0, Tensor::kMtpNormEmbedding);
    m->norm_hidden = bind.Floats(Scope::kMtp, 0, Tensor::kMtpNormHidden);
    m->attention_norm = bind.Floats(Scope::kMtp, 0, Tensor::kMixerNorm);
    m->ffn_norm = bind.Floats(Scope::kMtp, 0, Tensor::kFfnNorm);
    m->attention = bind.Attention(Scope::kMtp, 0);
    m->moe = bind.Moe(Scope::kMtp, 0, c.moe.experts);
    w->mtp = std::move(m);
  }
  if (c.vision) {
    auto v = std::make_unique<VisionWeights>();
    const auto matrix = [&](Tensor field, std::uint32_t i = 0) {
      return bind.Matrix(Scope::kVision, i, field);
    };
    v->patch = matrix(Tensor::kVisionPatch);
    v->pre_norm = bind.Floats(Scope::kVision, 0, Tensor::kVisionPreNorm);
    v->merge_norm = bind.Floats(Scope::kVision, 0, Tensor::kVisionMergeNorm);
    v->merge = matrix(Tensor::kVisionMerge);
    v->adapter_in = matrix(Tensor::kAdapterIn);
    v->adapter_out = matrix(Tensor::kAdapterOut);
    for (unsigned i = 0; i < c.vision->layers; ++i)
      v->layers.push_back(
          {bind.Floats(Scope::kVision, i, Tensor::kVisionAttentionNorm),
           bind.Floats(Scope::kVision, i, Tensor::kVisionFfnNorm),
           matrix(Tensor::kVisionQ, i), matrix(Tensor::kVisionK, i),
           matrix(Tensor::kVisionV, i), matrix(Tensor::kVisionOut, i),
           matrix(Tensor::kVisionGate, i), matrix(Tensor::kVisionUp, i),
           matrix(Tensor::kVisionDown, i)});
    w->vision = std::move(v);
  }
  return w;
}

}  // namespace gufo::models::mistral5
