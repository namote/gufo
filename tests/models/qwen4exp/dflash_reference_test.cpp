#include "src/families/qwen/draft_artifact.hpp"
// DFlash-2 Hugging Face checkpoint loading and the scalar draft forward
// (dflash_reference.hpp) on a tiny synthetic Qwen4-shaped drafter: causal
// blocks, two layers, conv taps 2, GQA. CPU only.

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/families/qwen/dflash/weights.hpp"
#include "tests/models/qwen4exp/dflash_reference.hpp"

namespace {

namespace fs = std::filesystem;
using gufo::speculative::IsSafetensorsDraft;
using gufo::speculative::QwenDFlashWeights;

int failures = 0;

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
  }
}

// Tiny topology (Qwen4 drafter ratios): 4 query / 2 KV heads of 16 lanes.
constexpr std::size_t kHidden = 64, kFfn = 96, kHeads = 4, kKvHeads = 2,
                      kHeadDim = 16, kLayers = 2, kVocab = 300, kRank = 8,
                      kTaps = 2, kGroup = 16, kTargets = 2, kBlock = 4,
                      kWindow = 16;
constexpr std::size_t kDynamic = 2 * kTaps * (kHidden / kGroup);

float Value(std::size_t index, std::size_t salt) {
  return std::sin(static_cast<float>(index * 7 + salt * 131 + 3)) * 0.25F;
}

std::uint16_t Bf16(float value) {
  return static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(value) >> 16);
}

float FromBf16(std::uint16_t value) {
  return std::bit_cast<float>(static_cast<std::uint32_t>(value) << 16);
}

struct Tensor {
  std::vector<std::size_t> shape;
  std::vector<std::uint16_t> data;  // BF16
};

/// The tensors of a synthetic checkpoint; norms near one so activations
/// stay well scaled.
std::map<std::string, Tensor> MakeTensors() {
  std::map<std::string, Tensor> tensors;
  std::size_t salt = 1;
  const auto add = [&](const std::string& name, std::vector<std::size_t> shape,
                       float offset = 0.0F) {
    std::size_t n = 1;
    for (auto d : shape)
      n *= d;
    Tensor t{std::move(shape), std::vector<std::uint16_t>(n)};
    for (std::size_t i = 0; i < n; ++i)
      t.data[i] = Bf16(offset + Value(i, salt));
    ++salt;
    tensors.emplace(name, std::move(t));
  };
  add("candidate_selector.predecessor_codebook", {kVocab, kRank});
  add("candidate_selector.successor_codebook", {kVocab, kRank});
  add("candidate_selector.hidden_projection.weight", {kRank, kHidden});
  add("fc.weight", {kHidden, kTargets * kHidden});
  add("hidden_norm.weight", {kHidden}, 1.0F);
  add("norm.weight", {kHidden}, 1.0F);
  for (std::size_t l = 0; l < kLayers; ++l) {
    const std::string p = "layers." + std::to_string(l) + ".";
    add(p + "input_layernorm.weight", {kHidden}, 1.0F);
    add(p + "post_attention_layernorm.weight", {kHidden}, 1.0F);
    add(p + "self_attn.q_proj.weight", {kHeads * kHeadDim, kHidden});
    add(p + "self_attn.k_proj.weight", {kKvHeads * kHeadDim, kHidden});
    add(p + "self_attn.v_proj.weight", {kKvHeads * kHeadDim, kHidden});
    add(p + "self_attn.o_proj.weight", {kHidden, kHeads * kHeadDim});
    add(p + "self_attn.q_norm.weight", {kHeadDim}, 1.0F);
    add(p + "self_attn.k_norm.weight", {kHeadDim}, 1.0F);
    add(p + "mlp.gate_proj.weight", {kFfn, kHidden});
    add(p + "mlp.up_proj.weight", {kFfn, kHidden});
    add(p + "mlp.down_proj.weight", {kHidden, kFfn});
    add(p + "attention_conv.base_kernel", {2, kTaps, kHidden});
    add(p + "attention_conv.kernel_projection.weight", {kDynamic, kHidden});
    add(p + "mlp_conv.base_kernel", {2, kTaps, kHidden});
    add(p + "mlp_conv.kernel_projection.weight", {kDynamic, kHidden});
  }
  return tensors;
}

void WriteSafetensors(const fs::path& path,
                      const std::map<std::string, Tensor>& tensors) {
  std::string header = "{\"__metadata__\":{\"format\":\"pt\"}";
  std::size_t offset = 0;
  for (const auto& [name, t] : tensors) {
    header += ",\"" + name + "\":{\"dtype\":\"BF16\",\"shape\":[";
    for (std::size_t i = 0; i < t.shape.size(); ++i)
      header += (i ? "," : "") + std::to_string(t.shape[i]);
    const std::size_t bytes = t.data.size() * 2;
    header += "],\"data_offsets\":[" + std::to_string(offset) + "," +
              std::to_string(offset + bytes) + "]}";
    offset += bytes;
  }
  header += "}";
  while (header.size() % 8 != 0)
    header += ' ';
  std::ofstream out(path, std::ios::binary);
  const std::uint64_t size = header.size();
  out.write(reinterpret_cast<const char*>(&size), sizeof(size));
  out << header;
  for (const auto& [name, t] : tensors)
    out.write(reinterpret_cast<const char*>(t.data.data()),
              static_cast<std::streamsize>(t.data.size() * 2));
}

std::string Config(const std::map<std::string, std::string>& overrides = {}) {
  std::map<std::string, std::string> fields{
      {"hidden_size", std::to_string(kHidden)},
      {"intermediate_size", std::to_string(kFfn)},
      {"num_attention_heads", std::to_string(kHeads)},
      {"num_key_value_heads", std::to_string(kKvHeads)},
      {"head_dim", std::to_string(kHeadDim)},
      {"num_hidden_layers", std::to_string(kLayers)},
      {"max_position_embeddings", "4096"},
      {"vocab_size", std::to_string(kVocab)},
      {"draft_vocab_size", std::to_string(kVocab)},
      {"rms_norm_eps", "1e-06"},
      {"rope_theta", "10000000"},
      {"partial_rotary_factor", "1.0"},
      {"rope_scaling", R"({"rope_theta":10000000,"partial_rotary_factor":1.0,)"
                       R"("rope_type":"default","use_fope":false})"},
      {"rope_is_neox_style", "true"},
      {"use_gemma_norm", "false"},
      {"attention_bias", "false"},
      {"hidden_act", "\"silu\""},
      {"is_causal", "true"},
      {"layer_types", R"(["sliding_attention","sliding_attention"])"},
      {"sliding_window", std::to_string(kWindow)},
      {"use_sliding_window", "true"},
      {"has_embed_tokens", "false"},
      {"dflash_config",
       R"({"block_size":4,"target_layer_ids":[1,3],"mask_token_id":299,)"
       R"("conv_kernel_size":2,"conv_group_size":16,"selector_rank":8,)"
       R"("selector_top_k":4,"output_multiplier":1.0,)"
       R"("final_logit_softcapping":null,"projector_type":null,)"
       R"("attention_sink_bias":false,"attention_value_scale":null})"},
  };
  for (const auto& [key, value] : overrides) {
    if (value.empty())
      fields.erase(key);
    else
      fields[key] = value;
  }
  std::string text = "{";
  for (const auto& [key, value] : fields)
    text += (text.size() > 1 ? "," : "") + ("\"" + key + "\":" + value);
  return text + "}";
}

void WriteCheckpoint(const fs::path& dir, const std::string& config,
                     const std::map<std::string, Tensor>& tensors) {
  fs::create_directories(dir);
  std::ofstream(dir / "config.json") << config;
  WriteSafetensors(dir / "model.safetensors", tensors);
}

void TestLoader(const fs::path& root,
                const std::map<std::string, Tensor>& tensors) {
  const auto dir = root / "ok";
  WriteCheckpoint(dir, Config(), tensors);
  Expect(IsSafetensorsDraft(dir) &&
             IsSafetensorsDraft(dir / "model.safetensors") &&
             !IsSafetensorsDraft(root / "drafter.gguf"),
         "checkpoint paths are recognized");
  for (const auto& path : {dir, dir / "model.safetensors"}) {
    std::string error;
    const auto w = QwenDFlashWeights::LoadFromSafetensors(path, &error);
    Expect(w.has_value(), "tiny checkpoint loads: " + error);
    if (!w)
      continue;
    const auto& c = w->config;
    const auto& d = w->dflash_config;
    Expect(c.hidden_size == kHidden && c.intermediate_size == kFfn &&
               c.num_attention_heads == kHeads &&
               c.num_key_value_heads == kKvHeads && c.head_dim == kHeadDim &&
               c.rotary_dim == kHeadDim && c.vocab_size == kVocab &&
               c.num_layers == kLayers && c.rope_theta == 1e7F,
           "config topology");
    Expect(d.causal && d.block_size == kBlock && d.mask_token_id == 299 &&
               d.conv_kernel_size == kTaps && d.conv_group_size == kGroup &&
               d.selector_rank == kRank && d.selector_top_k == 4 &&
               d.sliding_window == kWindow && d.num_layers == kLayers &&
               d.target_layer_ids == std::vector<std::uint32_t>{1, 3},
           "dflash config (layer outputs taken as written)");
    Expect(
        w->ContextCapacity(0) == 4096 && w->ContextCapacity(2048) == 4096 &&
            w->ContextCapacity(8192) == 8192 && c.context_length == 4096,
        "extension requires target opt-in and leaves native positions intact");
    auto edge = *w;
    edge.config.context_length = kWindow + kBlock;
    Expect(edge.ContextCapacity(8192) == 8192, "window and block fit exactly");
    for (auto length : {kWindow + kBlock - 1, kWindow - 1}) {
      edge.config.context_length = length;
      Expect(edge.ContextCapacity(8192) == length,
             "oversized window or block cannot extend");
    }
    edge.dflash_config.sliding_window = 0;
    Expect(edge.ContextCapacity(8192) == edge.config.context_length,
           "unwindowed attention cannot extend");
    Expect(w->storage != nullptr && w->token_embedding.empty() &&
               w->output.empty(),
           "the checkpoint keeps its storage and has no embedding or head");
    const auto same = [&](const gufo::core::weights::TensorRef& ref,
                          const std::string& name) {
      const auto& t = tensors.at(name);
      bool equal = ref.num_elements == t.data.size();
      for (std::size_t i = 0; equal && i < t.data.size(); ++i)
        equal = ref.Get(i) == FromBf16(t.data[i]);
      Expect(equal, "tensor " + name + " binds its bytes");
    };
    same(w->fc_norm, "hidden_norm.weight");
    same(w->output_norm, "norm.weight");
    same(w->fc_projection, "fc.weight");
    same(w->selector_predecessor, "candidate_selector.predecessor_codebook");
    same(w->layers[1].attention_conv_base,
         "layers.1.attention_conv.base_kernel");
    same(w->layers[1].ffn_conv_projection,
         "layers.1.mlp_conv.kernel_projection.weight");
    same(w->layers[0].transformer.ffn_norm,
         "layers.0.post_attention_layernorm.weight");
  }

  // Unsupported features and malformed tensors are refused, not guessed.
  const std::vector<std::pair<std::string, std::map<std::string, std::string>>>
      configs{
          {"gemma norm", {{"use_gemma_norm", "true"}}},
          {"attention bias", {{"attention_bias", "true"}}},
          {"non-neox rope", {{"rope_is_neox_style", "false"}}},
          {"yarn rope",
           {{"rope_scaling", R"({"rope_type":"yarn","factor":4.0})"}}},
          {"full attention layer",
           {{"layer_types", R"(["sliding_attention","full_attention"])"}}},
          {"no window", {{"use_sliding_window", "false"}}},
          {"own embedding", {{"has_embed_tokens", "true"}}},
          {"eps", {{"rms_norm_eps", "1e-05"}}},
          {"reduced draft vocabulary", {{"draft_vocab_size", "200"}}},
          {"missing dflash config", {{"dflash_config", ""}}},
      };
  for (std::size_t i = 0; i < configs.size(); ++i) {
    const auto& [label, overrides] = configs[i];
    const auto bad = root / ("bad-" + std::to_string(i));
    WriteCheckpoint(bad, Config(overrides), tensors);
    std::string error;
    Expect(!QwenDFlashWeights::LoadFromSafetensors(bad, &error).has_value() &&
               !error.empty(),
           "refuses " + label);
  }
  auto transposed = tensors;
  auto& k = transposed.at("layers.1.self_attn.k_proj.weight");
  k.shape = {kHidden, kKvHeads * kHeadDim};
  const auto bad = root / "transposed";
  WriteCheckpoint(bad, Config(), transposed);
  std::string error;
  Expect(!QwenDFlashWeights::LoadFromSafetensors(bad, &error).has_value() &&
             error.find("shape") != std::string::npos,
         "refuses a transposed projection");
  auto missing = tensors;
  missing.erase("layers.0.mlp_conv.base_kernel");
  WriteCheckpoint(root / "missing", Config(), missing);
  Expect(!QwenDFlashWeights::LoadFromSafetensors(root / "missing", &error)
              .has_value(),
         "refuses a missing tensor");
}

std::vector<float> Features(std::size_t rows, std::size_t salt) {
  std::vector<float> f(rows * kTargets * kHidden);
  for (std::size_t i = 0; i < f.size(); ++i)
    f[i] = Value(i, salt) * 4.0F;
  return f;
}

std::vector<float> Embeddings(std::size_t rows, std::size_t salt) {
  std::vector<float> e(rows * kHidden);
  for (std::size_t i = 0; i < e.size(); ++i)
    e[i] = Value(i, salt);
  return e;
}

float MaxDifference(std::span<const float> a, std::span<const float> b) {
  float worst = a.size() == b.size() ? 0.0F : INFINITY;
  for (std::size_t i = 0; i < a.size() && i < b.size(); ++i)
    worst = std::max(worst, std::abs(a[i] - b[i]));
  return worst;
}

bool AllFinite(std::span<const float> values) {
  return std::ranges::all_of(values, [](float v) { return std::isfinite(v); });
}

void TestForward(const QwenDFlashWeights& weights) {
  using gufo::test::dflash::Drafter;
  constexpr std::uint32_t kContext = 40;
  const auto features = Features(kContext, 50);
  const auto block = Embeddings(kBlock, 60);
  const auto row = [](std::span<const float> v, std::size_t r,
                      std::size_t width) {
    return v.subspan(r * width, width);
  };

  Drafter full(weights, 64);
  full.Inject(features, 0, kContext);
  const auto base = full.Block(block, kContext);
  Expect(base.normalized.size() == kBlock * kHidden &&
             base.selector_hidden.size() == (kBlock - 1) * kRank &&
             AllFinite(base.normalized) && AllFinite(base.selector_hidden),
         "block outputs are finite and shaped");

  // Injecting in pieces equals one injection.
  Drafter pieces(weights, 64);
  pieces.Inject(std::span(features).first(13 * kTargets * kHidden), 0, 13);
  pieces.Inject(std::span(features).subspan(13 * kTargets * kHidden), 13,
                kContext - 13);
  Expect(pieces.Floor() == 0 &&
             MaxDifference(pieces.Block(block, kContext).normalized,
                           base.normalized) == 0.0F,
         "contiguous injections keep the whole history");

  // Causal block: a later row never changes an earlier one; the anchor row
  // alone in a two-row block matches.
  auto changed = block;
  for (std::size_t i = 2 * kHidden; i < changed.size(); ++i)
    changed[i] += 0.5F;
  const auto later = full.Block(changed, kContext);
  Expect(MaxDifference(row(later.normalized, 0, kHidden),
                       row(base.normalized, 0, kHidden)) == 0.0F &&
             MaxDifference(row(later.normalized, 1, kHidden),
                           row(base.normalized, 1, kHidden)) == 0.0F,
         "causal rows ignore later block rows");
  Expect(MaxDifference(row(later.normalized, 3, kHidden),
                       row(base.normalized, 3, kHidden)) > 1e-4F,
         "a changed row changes its own output");
  const auto pair = full.Block(std::span(block).first(2 * kHidden), kContext);
  Expect(MaxDifference(pair.normalized,
                       std::span(base.normalized).first(2 * kHidden)) < 1e-6F,
         "a shorter block computes the same leading rows");

  // A bidirectional drafter (the 27B's) lets later rows reach row 0.
  auto bidirectional = weights;
  bidirectional.dflash_config.causal = false;
  Drafter both(bidirectional, 64);
  both.Inject(features, 0, kContext);
  Expect(MaxDifference(
             row(both.Block(changed, kContext).normalized, 0, kHidden),
             row(both.Block(block, kContext).normalized, 0, kHidden)) > 1e-5F,
         "non-causal rows read later block rows");

  // The sliding window: queries at 40.. never see positions <= 24.
  auto old_changed = features;
  for (std::size_t i = 20 * kTargets * kHidden; i < 21 * kTargets * kHidden;
       ++i)
    old_changed[i] += 1.0F;
  Drafter old_rows(weights, 64);
  old_rows.Inject(old_changed, 0, kContext);
  Expect(MaxDifference(old_rows.Block(block, kContext).normalized,
                       base.normalized) == 0.0F,
         "rows beyond the window are not attended");
  auto recent_changed = features;
  for (std::size_t i = 35 * kTargets * kHidden; i < 36 * kTargets * kHidden;
       ++i)
    recent_changed[i] += 1.0F;
  Drafter recent(weights, 64);
  recent.Inject(recent_changed, 0, kContext);
  Expect(MaxDifference(recent.Block(block, kContext).normalized,
                       base.normalized) > 1e-5F,
         "rows inside the window are attended");

  // A gap restarts the history (the executor's history floor): what came
  // before the gap no longer matters.
  Drafter gap(weights, 64);
  gap.Inject(std::span(features).first(30 * kTargets * kHidden), 0, 30);
  gap.Inject(std::span(features).subspan(34 * kTargets * kHidden), 34, 6);
  Drafter fresh(weights, 64);
  fresh.Inject(Features(30, 99), 0, 30);  // other rows below the floor
  fresh.Inject(std::span(features).subspan(34 * kTargets * kHidden), 34, 6);
  Expect(gap.Floor() == 34 && fresh.Floor() == 34 && gap.Injected() == 40,
         "a gap sets the floor");
  Expect(MaxDifference(gap.Block(block, kContext).normalized,
                       fresh.Block(block, kContext).normalized) == 0.0F,
         "rows below the floor are not attended");
  Drafter rewind(weights, 64);
  rewind.Inject(features, 0, kContext);
  rewind.Inject(std::span(features).subspan(36 * kTargets * kHidden), 36, 4);
  Expect(rewind.Floor() == 36, "a rewind also sets the floor");

  // The greedy selector chain: top-k over the generation vocabulary, a
  // low-rank rerank from the previous proposal.
  std::vector<float> logits((kBlock - 1) * kVocab);
  for (std::size_t i = 0; i < logits.size(); ++i)
    logits[i] = Value(i, 70) * 8.0F;
  const auto tokens =
      full.GreedySelect(logits, base.selector_hidden, 7, kVocab, kVocab - 4);
  Expect(tokens.size() == kBlock - 1, "one proposal per draft row");
  std::uint32_t previous = 7;
  for (std::size_t s = 0; s < tokens.size(); ++s) {
    const auto rowv =
        std::span<const float>(logits).subspan(s * kVocab, kVocab);
    std::size_t above = 0;
    for (std::size_t v = 0; v < kVocab - 4; ++v)
      above += rowv[v] > rowv[tokens[s]];
    Expect(tokens[s] < kVocab - 4 && above < 4,
           "each proposal is among the top-k generation tokens");
    double chosen = rowv[tokens[s]];
    for (std::size_t r = 0; r < kRank; ++r)
      chosen += static_cast<double>(
                    weights.selector_predecessor.Get(previous * kRank + r)) *
                base.selector_hidden[s * kRank + r] *
                weights.selector_successor.Get(tokens[s] * kRank + r);
    Expect(std::isfinite(chosen), "selector score is finite");
    previous = tokens[s];
  }
}

}  // namespace

int main(int argc, char** argv) {
  const bool loader_only =
      argc == 2 && std::string_view(argv[1]) == "--loader-only";
  if (argc != 1 && !loader_only)
    return 2;
  const auto root =
      fs::temp_directory_path() /
      ("gufo-dflash2-reference-" + std::to_string(std::random_device{}()));
  const auto tensors = MakeTensors();
  TestLoader(root, tensors);
  if (!loader_only) {
    std::string error;
    const auto weights =
        QwenDFlashWeights::LoadFromSafetensors(root / "ok", &error);
    if (weights)
      TestForward(*weights);
    else
      Expect(false, "tiny checkpoint loads for the forward: " + error);
  }
  std::error_code ec;
  fs::remove_all(root, ec);
  if (failures != 0) {
    std::cerr << failures << " failure(s)\n";
    return 1;
  }
  std::cout << "qwen4exp_dflash_reference_test: ALL TESTS PASSED\n";
  return 0;
}
