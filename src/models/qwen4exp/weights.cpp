#include <algorithm>
#include <cstring>
#include <deque>
#include <initializer_list>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "src/core/quant/ggml_dequant.hpp"
#include "src/core/weights/gguf_matrix_binder.hpp"
#include "src/families/qwen/gguf_vocab.hpp"
#include "src/models/qwen4exp/route_policy.hpp"
#include "src/models/qwen4exp/weight_map.hpp"

namespace gufo::models::qwen4exp {
namespace {

using core::GgmlType;

struct Binder : core::weights::GgufMatrixBinder {
  using GgufMatrixBinder::GgufMatrixBinder;

  /// Binds two projections of one input that Flash-Next stores as separate
  /// tensors and Qwen4 as one `combined` tensor whose first `first_rows` rows
  /// are `first`. Exactly one layout must be present.
  void Pair(const std::string& combined, const std::string& first_name,
            std::uint64_t first_rows, const std::string& second_name,
            std::uint64_t second_rows, std::uint64_t cols,
            route::UploadRole role, TensorRef& first, TensorRef& second) {
    const bool has_combined = reader().FindTensor(combined) != nullptr;
    const bool has_first = reader().FindTensor(first_name) != nullptr;
    const bool has_second = reader().FindTensor(second_name) != nullptr;
    if (has_combined && (has_first || has_second)) {
      Fail("tensor " + combined + " conflicts with " + first_name + " / " +
           second_name + "; the file has both layouts");
    } else if (has_combined) {
      const TensorRef whole =
          Get(combined, cols, first_rows + second_rows, 1, {role});
      if (whole.cols != 0) {
        first = RowSlice(whole, 0, first_rows);
        second = RowSlice(whole, first_rows, second_rows);
      }
    } else if (!has_first && !has_second) {
      Fail("missing tensors: need either " + first_name + " + " + second_name +
           " or " + combined);
    } else {
      first = Get(first_name, cols, first_rows, 1, {role});
      second = Get(second_name, cols, second_rows, 1, {role});
    }
  }

  /// Binds the mixer's down/up/inject matrices. Flash-Next stores `_down` and
  /// `_inject` separately; Qwen4 stores `_down_inject`, whose first
  /// hc_low_rank rows are the down projection and last hc_count rows the
  /// inject rows. Exactly one form must be present.
  HcMixer Mixer(const std::string& prefix, const Config& c, bool with_inject) {
    HcMixer m;
    const std::uint64_t hc_dim = c.HcDim();
    constexpr auto dense = route::UploadRole::kDenseMatrix;
    constexpr auto inject = route::UploadRole::kHcInject;
    m.norm = Get(prefix + "_norm.weight", hc_dim, 1, 1, {GgmlType::kF32});
    const std::string combined_name = prefix + "_down_inject.weight";
    const bool combined =
        with_inject && reader().FindTensor(combined_name) != nullptr;
    if (combined) {
      if (reader().FindTensor(prefix + "_down.weight") != nullptr ||
          reader().FindTensor(prefix + "_inject.weight") != nullptr) {
        Fail("tensor " + combined_name + " conflicts with " + prefix +
             "_down.weight / " + prefix +
             "_inject.weight; the file has both HC mixer layouts");
        return m;
      }
      // The first hc_low_rank rows upload as the down projection, the rest
      // as inject rows: the format must suit both.
      const TensorRef whole =
          Get(combined_name, hc_dim, c.hc_low_rank + c.hc_count, 1,
              {dense, inject});
      if (whole.cols != 0) {
        m.down = RowSlice(whole, 0, c.hc_low_rank);
        m.inject = RowSlice(whole, c.hc_low_rank, c.hc_count);
      }
    } else {
      if (with_inject &&
          reader().FindTensor(prefix + "_down.weight") == nullptr &&
          reader().FindTensor(prefix + "_inject.weight") == nullptr) {
        Fail("missing HC mixer tensors: need either " + prefix +
             "_down.weight + " + prefix + "_inject.weight or " + combined_name);
        return m;
      }
      m.down = Get(prefix + "_down.weight", hc_dim, c.hc_low_rank, 1, {dense});
      if (with_inject) {
        m.inject =
            Get(prefix + "_inject.weight", hc_dim, c.hc_count, 1, {inject});
      }
    }
    m.up = Get(prefix + "_up.weight", c.hc_low_rank, hc_dim, 1, {dense});
    return m;
  }

  LayerWeights Layer(const Config& c, std::uint32_t il, bool linear, bool ple,
                     bool nextn) {
    LayerWeights l;
    l.linear = linear;
    const std::string p = "blk." + std::to_string(il) + ".";
    const std::uint64_t hidden = c.hidden_size;
    const auto dense = route::UploadRole::kDenseMatrix;
    VisitLayerFields(c, linear, ple, nextn, [&](const LayerField& f) {
      l.*f.member = f.member == &LayerWeights::ple_conv1d
                        ? FloatVector(p + f.gguf, f.cols, f.rows)
                        : Get(p + f.gguf, f.cols, f.rows, f.experts, {f.role});
    });
    l.hc_attn = Mixer(p + "hc_attn", c, true);
    l.hc_ffn = Mixer(p + "hc_ffn", c, true);

    if (linear) {
      Pair(p + "attn_qkv_gate.weight", p + "attn_qkv.weight",
           c.SsmConvChannels(), p + "attn_gate.weight", c.SsmValueDim(), hidden,
           route::UploadRole::kDenseMatrix, l.ssm_qkv, l.ssm_gate);
      // Qwen4's combined tensor holds the beta rows first, then alpha.
      Pair(p + "ssm_beta_alpha.weight", p + "ssm_beta.weight",
           c.ssm_num_v_heads, p + "ssm_alpha.weight", c.ssm_num_v_heads, hidden,
           route::UploadRole::kSsmGate, l.ssm_beta, l.ssm_alpha);
    } else {
      l.indexer_q = Get(p + "indexer.q_proj.weight", hidden,
                        c.indexer_heads * c.indexer_head_dim, 1, {dense});
      l.indexer_k = Get(p + "indexer.k_proj.weight", hidden, c.indexer_head_dim,
                        1, {dense});
    }
    if (nextn) {
      l.nextn_eh_proj =
          Get(p + "nextn.eh_proj.weight", 2 * hidden, hidden, 1, {dense});
      l.nextn_head = Mixer(p + "nextn.hc_head", c, false);
    }
    return l;
  }
};

}  // namespace

HcMixer BindHcMixer(const core::GgufReader& reader, const std::string& prefix,
                    const Config& config, bool with_inject,
                    std::string* error_msg) {
  Binder b{reader, error_msg};
  HcMixer m = b.Mixer(prefix, config, with_inject);
  return b.ok() ? m : HcMixer{};
}

LayerWeights BindLayer(
    const core::GgufReader& reader, const Config& config, std::uint32_t il,
    bool linear, bool ple, bool nextn,
    std::shared_ptr<std::deque<std::vector<float>>>& converted,
    std::string* error_msg) {
  Binder b{reader, error_msg};
  LayerWeights l = b.Layer(config, il, linear, ple, nextn);
  converted = b.converted;
  return b.ok() ? l : LayerWeights{};
}

namespace {
std::optional<ModelWeights> BindModel(const core::GgufReader& reader,
                                      std::string* error_msg,
                                      Binder::Payload payload) {
  auto config = Config::FromGguf(reader, true, error_msg);
  if (!config.has_value()) {
    return std::nullopt;
  }
  Binder b{reader, error_msg, payload};
  ModelWeights w;
  w.config = *config;
  const Config& c = w.config;

  {
    // The vocabulary is the embedding row count; no metadata key carries it.
    const auto* info = reader.FindTensor("token_embd.weight");
    if (info == nullptr || info->dimensions.size() != 2) {
      b.Fail("missing token_embd.weight");
      return std::nullopt;
    }
    w.config.vocab_size = static_cast<std::uint32_t>(info->dimensions[1]);
    const auto generation =
        qwen::GgufGenerationVocabSize(reader, w.config.vocab_size, error_msg);
    if (!generation)
      return std::nullopt;
    w.config.generation_vocab_size = *generation;
  }
  w.token_embd = b.Get("token_embd.weight", c.hidden_size, c.vocab_size, 1,
                       {route::UploadRole::kTokenEmbedding});
  w.output = b.Get("output.weight", c.hidden_size, c.vocab_size, 1,
                   {route::UploadRole::kOutputHead}, false);
  if (w.output.cols == 0) {
    w.output = w.token_embd;
  }
  w.hc_head = b.Mixer("output_hc", c, false);
  if (c.ple_layer >= 0) {
    // The converter may pad the table beyond the hashed range, so take the
    // row count from the file and only check that it covers every head.
    const auto* info = reader.FindTensor("per_layer_token_embd.weight");
    const std::uint64_t rows = info != nullptr && info->dimensions.size() == 2
                                   ? info->dimensions[1]
                                   : 0;
    if (rows < c.ple_rows) {
      b.Fail("per_layer_token_embd.weight is missing or too short");
    } else {
      w.ple_table =
          b.Get("per_layer_token_embd.weight", c.ple_head_dim, rows, 1,
                {GgmlType::kIQ4_NL, GgmlType::kBF16, GgmlType::kQ8_0});
    }
  }
  w.layers.reserve(c.num_layers);
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    w.layers.push_back(
        b.Layer(c, il, c.IsLinearLayer(il), c.IsPleLayer(il), false));
  }
  if (!b.ok()) {
    return std::nullopt;
  }
  w.converted = b.converted;
  return w;
}

}  // namespace

std::optional<ModelWeights> ModelWeights::Bind(const core::GgufReader& reader,
                                               std::string* error_msg) {
  return BindModel(reader, error_msg, Binder::Payload::Bind);
}

bool ValidateGgufWeightLayout(const core::GgufReader& reader,
                              std::string* error_msg) {
  return BindModel(reader, error_msg, Binder::Payload::Describe).has_value();
}

std::optional<MtpWeights> MtpWeights::Bind(const core::GgufReader& reader,
                                           const Config& trunk,
                                           std::string* error_msg) {
  auto config = Config::FromGguf(reader, false, error_msg);
  if (!config.has_value()) {
    return std::nullopt;
  }
  Binder b{reader, error_msg};
  if (!config->MtpMatches(trunk)) {
    b.Fail(
        "MTP sidecar architecture or inference constants differ from the "
        "trunk");
    return std::nullopt;
  }
  MtpWeights m;
  m.config = *config;
  m.config.vocab_size = trunk.vocab_size;
  m.config.generation_vocab_size = trunk.generation_vocab_size;
  // The draft block is a full-attention layer at index num_layers.
  m.block = b.Layer(m.config, m.config.num_layers, false, false, true);
  if (!b.ok()) {
    return std::nullopt;
  }
  m.converted = b.converted;
  return m;
}

}  // namespace gufo::models::qwen4exp
