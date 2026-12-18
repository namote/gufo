#include "src/models/mistral5/weight_map.hpp"

#include <utility>

namespace gufo::models::mistral5 {
namespace {

using core::weights::DType;
using Shape = std::vector<std::uint64_t>;

class Builder {
public:
  explicit Builder(const Config& c) : c_(c) {}

  std::vector<TensorSpec> Build() && {
    const auto& c = c_;
    const auto dim = c.hidden;
    At(Scope::kModel, 0, "");
    Vector(Tensor::kFinalNorm, "norm", dim);
    Vector(Tensor::kReadout, "wide_residual_readout.read_logit",
           c.residual.streams, "");
    Matrix(Tensor::kTokenEmbedding, "tok_embeddings", c.vocab, dim, false);
    Matrix(Tensor::kOutput, "output", c.vocab, dim, false);

    for (std::uint32_t b = 0; b < c.blocks.size(); ++b) {
      const auto& block = c.blocks[b];
      At(Scope::kBlock, b, "layers." + std::to_string(block.mixer_layer) + ".");
      Vector(Tensor::kMixerNorm, "attention_norm", dim);
      Connection(false, "attention_connection");
      if (block.kind.mixer.recurrent)
        Gdp();
      else
        Attention(c.attention);
      if (block.kind.feed == FeedForward::None)
        continue;
      At(Scope::kBlock, b, "layers." + std::to_string(block.ffn_layer) + ".");
      Vector(Tensor::kFfnNorm, "ffn_norm", dim);
      Connection(true, "ffn_connection");
      if (block.kind.feed == FeedForward::Dense) {
        Matrix(Tensor::kDenseUp, "ffn.ffn.w1", c.dense_hidden, dim, Ffn8());
        Matrix(Tensor::kDenseDown, "ffn.ffn.w2", dim, c.dense_hidden, Ffn8());
      } else {
        Vector(Tensor::kShortcutRead, "shortcut_moe_reader.read_logit",
               c.residual.streams, "");
        Moe();
      }
    }

    if (c.mtp) {
      At(Scope::kMtp, 0, "");
      Matrix(Tensor::kMtpInput, "mtp_linear", dim, 2 * std::uint64_t{dim},
             Ffn8());
      Vector(Tensor::kMtpNorm, "mtp_norm", dim);
      Vector(Tensor::kMtpNormEmbedding, "mtp_norm_e", dim);
      Vector(Tensor::kMtpNormHidden, "mtp_norm_h", dim);
      for (std::uint32_t i = 0; i < c.mtp->layers; ++i) {
        At(Scope::kMtp, i, "mtp_layers." + std::to_string(i) + ".");
        Vector(Tensor::kMixerNorm, "attention_norm", dim);
        Attention({c.attention.heads, c.attention.kv_heads,
                   c.attention.head_dim, c.mtp->indexer});
        Vector(Tensor::kFfnNorm, "ffn_norm", dim);
        Moe();
      }
    }

    if (c.vision)
      Vision(*c.vision);
    return std::move(specs_);
  }

private:
  void At(Scope scope, std::uint32_t index, std::string prefix) {
    scope_ = scope;
    index_ = index;
    prefix_ = std::move(prefix);
  }

  void Add(Tensor field, Part part, std::string name, DType dtype, Shape shape,
           std::uint32_t expert = 0) {
    specs_.push_back({field,
                      part,
                      scope_,
                      index_,
                      expert,
                      {prefix_ + name, dtype, std::move(shape)}});
  }

  // A norm or logit vector; `suffix` follows the name.
  void Vector(Tensor field, const std::string& name, std::uint64_t size,
              const char* suffix = ".weight", DType dtype = DType::kBF16) {
    Add(field, Part::kWeight, name + suffix, dtype, {size});
  }

  void Matrix(Tensor field, const std::string& name, std::uint64_t rows,
              std::uint64_t cols, bool qscale) {
    Add(field, Part::kWeight, name + ".weight", DType::kBF16, {rows, cols});
    if (qscale)
      Add(field, Part::kQscale, name + ".qscale_weight", DType::kF32,
          {rows, cols / c_.quantization->block_in});
  }

  // The reader of a residual connection and its writer.
  void Connection(bool ffn, const std::string& name) {
    const auto s = c_.residual.streams;
    Vector(ffn ? Tensor::kFfnRead : Tensor::kMixerRead,
           name + ".reader.read_logit", s, "");
    Vector(ffn ? Tensor::kFfnWrite : Tensor::kMixerWrite,
           name + ".writer.write_logit", s, "");
    Vector(ffn ? Tensor::kFfnRetention : Tensor::kMixerRetention,
           name + ".writer.discount.retention_logit", s, "");
  }

  bool Ffn8() const { return c_.quantization.has_value(); }

  void Gdp() {
    const auto& g = c_.gdp;
    const std::uint64_t dim = c_.hidden, h = g.heads;
    const auto q = h * g.qk_head_dim, k = q * g.householder,
               v = h * g.householder * g.v_head_dim, out = h * g.v_head_dim;
    const auto p = std::string("attention.");
    Matrix(Tensor::kGdpQ, p + "wq", q, dim, false);
    Matrix(Tensor::kGdpK, p + "wk", k, dim, false);
    Matrix(Tensor::kGdpV, p + "wv", v, dim, false);
    Matrix(Tensor::kGdpGate, p + "wo_gate", out, dim, false);
    Matrix(Tensor::kGdpDecay, p + "w_decay", h, dim, false);
    Matrix(Tensor::kGdpBeta, p + "w_beta", h * g.householder, dim, false);
    Matrix(Tensor::kGdpOut, p + "wo", dim, out, false);
    Matrix(Tensor::kGdpQConv, p + "q_conv1d", q, g.conv_kernel, false);
    Matrix(Tensor::kGdpKConv, p + "k_conv1d", k, g.conv_kernel, false);
    Matrix(Tensor::kGdpVConv, p + "v_conv1d", v, g.conv_kernel, false);
    Vector(Tensor::kGdpALog, p + "decay.A_log", h, "");
    Vector(Tensor::kGdpDtBias, p + "decay.dt_bias", h, "");
    Vector(Tensor::kGdpNorm, p + "o_norm", out);
  }

  void Attention(const mistral5::Attention& a) {
    const std::uint64_t dim = c_.hidden, q = a.heads * a.head_dim,
                        kv = a.kv_heads * a.head_dim;
    const bool mx = c_.quantization && c_.quantization->attention_projections;
    Matrix(Tensor::kAttentionQ, "attention.wq", q, dim, mx);
    Matrix(Tensor::kAttentionK, "attention.wk", kv, dim, mx);
    Matrix(Tensor::kAttentionV, "attention.wv", kv, dim, mx);
    Matrix(Tensor::kAttentionOut, "attention.wo", dim, q, mx);
    const auto& x = a.indexer;
    const auto p = std::string("attention.indexer.");
    Matrix(Tensor::kIndexerQ, p + "wq_b", std::uint64_t{x.heads} * x.head_dim,
           dim, c_.quantization && c_.quantization->indexer_q_projection);
    Vector(Tensor::kIndexerQNorm, p + "q_input_norm", dim);
    Add(Tensor::kIndexerQNorm, Part::kBias, p + "q_input_norm.bias",
        DType::kBF16, {dim});
    Matrix(Tensor::kIndexerK, p + "wk", x.head_dim, dim, false);
    Vector(Tensor::kIndexerKNorm, p + "k_norm", x.head_dim);
    Add(Tensor::kIndexerKNorm, Part::kBias, p + "k_norm.bias", DType::kBF16,
        {x.head_dim});
    Matrix(Tensor::kIndexerHeadWeights, p + "weights_proj", x.heads, dim,
           false);
  }

  void Moe() {
    const auto& m = c_.moe;
    const std::uint64_t dim = c_.hidden, lat = m.latent_dim,
                        hid = m.expert_hidden;
    Vector(Tensor::kShortcutNorm, "shortcut_moe_pre_norm", dim);
    Matrix(Tensor::kRouter, "gate", m.experts, dim, false);
    Vector(Tensor::kRouterBias, "router_biases", m.experts, "", DType::kF32);
    Matrix(Tensor::kLatentDown, "routed_expert_down_proj", lat, dim, false);
    Vector(Tensor::kLatentNorm, "routed_expert_norm", lat);
    Matrix(Tensor::kLatentUp, "routed_expert_up_proj", dim, lat, false);
    // Packed MXFP4: two e2m1 values per byte along the input, one E8M0 scale
    // byte per quant::kMxfp4Block inputs.
    const auto packed = [&](Tensor field, const std::string& name,
                            std::uint64_t rows, std::uint64_t cols,
                            std::uint32_t e) {
      Add(field, Part::kWeight, name + ".weight", DType::kU8, {rows, cols / 2},
          e);
      Add(field, Part::kBlockScale, name + ".weight_scale", DType::kU8,
          {rows, cols / quant::kMxfp4Block}, e);
    };
    for (std::uint32_t e = 0; e < m.experts; ++e) {
      const auto p = "experts." + std::to_string(e) + ".";
      packed(Tensor::kExpertUp, p + "w1", hid, lat, e);
      packed(Tensor::kExpertDown, p + "w2", lat, hid, e);
    }
    Matrix(Tensor::kSharedUp, "shared_experts.w1", hid, dim, Ffn8());
    Matrix(Tensor::kSharedDown, "shared_experts.w2", dim, hid, Ffn8());
  }

  void Vision(const mistral5::Vision& v) {
    const std::uint64_t dim = c_.hidden, vh = v.hidden, vi = v.intermediate;
    At(Scope::kVision, 0, "");
    Add(Tensor::kVisionPatch, Part::kWeight, "vision_encoder.patch_conv.weight",
        DType::kBF16, {vh, v.channels, v.patch, v.patch});
    Vector(Tensor::kVisionPreNorm, "vision_encoder.ln_pre", vh);
    Vector(Tensor::kVisionMergeNorm, "pre_mm_projector_norm", vh);
    Matrix(Tensor::kVisionMerge, "patch_merger.merging_layer", vh,
           vh * v.merge * v.merge, false);
    Matrix(Tensor::kAdapterIn, "vision_language_adapter.w_in", dim, vh, false);
    Matrix(Tensor::kAdapterOut, "vision_language_adapter.w_out", dim, dim,
           false);
    for (std::uint32_t i = 0; i < v.layers; ++i) {
      At(Scope::kVision, i,
         "vision_encoder.transformer.layers." + std::to_string(i) + ".");
      Vector(Tensor::kVisionAttentionNorm, "attention_norm", vh);
      Matrix(Tensor::kVisionQ, "attention.wq", vh, vh, false);
      Matrix(Tensor::kVisionK, "attention.wk", vh, vh, false);
      Matrix(Tensor::kVisionV, "attention.wv", vh, vh, false);
      Matrix(Tensor::kVisionOut, "attention.wo", vh, vh, false);
      Vector(Tensor::kVisionFfnNorm, "ffn_norm", vh);
      Matrix(Tensor::kVisionGate, "feed_forward.w1", vi, vh, false);
      Matrix(Tensor::kVisionDown, "feed_forward.w2", vh, vi, false);
      Matrix(Tensor::kVisionUp, "feed_forward.w3", vi, vh, false);
    }
  }

  const Config& c_;
  Scope scope_{Scope::kModel};
  std::uint32_t index_{};
  std::string prefix_;
  std::vector<TensorSpec> specs_;
};

}  // namespace

std::vector<TensorSpec> WeightMap(const Config& config) {
  return Builder(config).Build();
}

std::vector<std::string> CheckWeights(
    const Config& config, const core::weights::IndexedTensors& checkpoint) {
  std::vector<core::weights::ExpectedTensor> expected;
  for (auto& spec : WeightMap(config))
    expected.push_back(std::move(spec.tensor));
  return core::weights::CheckClaims(checkpoint, expected);
}

}  // namespace gufo::models::mistral5
