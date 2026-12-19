#include "src/models/mistral5/config.hpp"

#include <algorithm>
#include <stdexcept>
#include <vector>

#include "src/core/media/image_resize.hpp"
#include "src/families/decoder/trunk_plan.hpp"
#include "src/models/mistral5/image.hpp"
#include "tests/models/mistral5/fixture.hpp"

namespace m5 = gufo::models::mistral5;
namespace decoder = gufo::families::decoder;
using gufo::json::Value;

namespace {

std::vector<std::uint32_t> BlocksWhere(const m5::Config& c, auto predicate) {
  std::vector<std::uint32_t> out;
  for (std::uint32_t b = 0; b < c.blocks.size(); ++b)
    if (predicate(c.blocks[b]))
      out.push_back(b);
  return out;
}

void ImageGeometry() {
  const auto v = *m5::Config::Parse(Fixture()).vision;
  using Detail = gufo::tokenization::ChatMessage::ImageDetail;
  Check(m5::GridFor(v, 1, 1, Detail::kAuto) == m5::ImageGrid{1, 1},
        "minimum image");
  Check(m5::GridFor(v, 2800, 1400, Detail::kAuto) == m5::ImageGrid{55, 28},
        "fit then ceil to merged patches");
  Check(m5::GridFor(v, 1540, 1540, Detail::kLow) == m5::ImageGrid{18, 18},
        "low detail within 512 pixels");
  Check(m5::GridFor(v, 3080, 57, Detail::kAuto) == m5::ImageGrid{55, 1},
        "half-pixel tie rounds to even before patch rounding");
  const std::uint8_t edge[]{0, 0, 0, 255, 255, 255};
  const auto resized = gufo::core::ResizeRgbCubicF32(edge, 2, 1, 4, 1);
  Check(std::abs(resized[0] + 255.F * 27 / 256) < 1e-5F &&
            std::abs(resized.back() - 255.F * 283 / 256) < 1e-5F,
        "cubic edges preserve overshoot in float");
  const std::uint8_t tall[]{0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3};
  const auto reduced = gufo::core::ResizeRgbCubicF32(tall, 1, 4, 5, 1);
  Check(std::abs(reduced.at(7) - 1.5F) < 1e-5F,
        "vertical first keeps fractional samples");
}

void ReleasedConfig() {
  const auto c = m5::Config::Parse(Fixture());
  Check(c.hidden == 3072 && c.sublayers == 72 && c.vocab == 262144 &&
            c.dense_hidden == 12288 && c.norm_eps == 1e-5F &&
            c.activation_clamp == 16.0F && c.logits_fp32,
        "trunk fields");
  Check(c.attention.heads == 16 && c.attention.kv_heads == 1 &&
            c.attention.head_dim == 256,
        "attention fields");
  const auto& x = c.attention.indexer;
  Check(x.top_k == 2048 && x.heads == 4 && x.head_dim == 128 &&
            x.norm_eps == 1e-6F && x.fp8_keys && x.fp8_kv_cache,
        "indexer fields");
  Check(c.gdp.heads == 24 && c.gdp.qk_head_dim == 128 &&
            c.gdp.v_head_dim == 64 && c.gdp.conv_kernel == 4 &&
            c.gdp.householder == 3,
        "GDP fields");
  Check(c.moe.experts == 512 && c.moe.experts_per_token == 10 &&
            c.moe.expert_hidden == 4096 && c.moe.latent_dim == 768 &&
            c.moe.routed_scale == 3.16F,
        "MoE fields");
  Check(c.residual.streams == 3 && c.residual.max_forget == 0.1F,
        "wide residual fields");
  Check(c.quantization && c.quantization->block_in == 32 &&
            c.quantization->attention_projections &&
            c.quantization->indexer_q_projection,
        "quantization fields");
  Check(c.mtp && c.mtp->layers == 1 && c.mtp->depth == 3 &&
            c.mtp->indexer.top_k == 2048 && !c.mtp->indexer.fp8_kv_cache,
        "MTP fields");
  Check(c.vision && c.vision->hidden == 2048 && c.vision->layers == 30 &&
            c.vision->heads == 16 && c.vision->intermediate == 6144 &&
            c.vision->patch == 14 && c.vision->merge == 2 &&
            c.vision->image_token == 10 && c.vision->image_break_token == 12 &&
            c.vision->image_end_token == 13,
        "vision fields");

  // DEFINITION.md section a.
  Check(c.blocks.size() == 40, "40 blocks");
  using V = std::vector<std::uint32_t>;
  Check(BlocksWhere(c, [](const auto& b) { return !b.kind.mixer.recurrent; }) ==
            V{3, 7, 12, 17, 22, 27, 32, 36},
        "attention blocks");
  Check(BlocksWhere(c,
                    [](const auto& b) {
                      return b.kind.feed == decoder::FeedForward::None;
                    }) == V{2, 6, 11, 16, 21, 26, 31, 35},
        "blocks without FFN");
  Check(BlocksWhere(c,
                    [](const auto& b) {
                      return b.kind.feed == decoder::FeedForward::Dense;
                    }) == V{0, 1, 38, 39},
        "dense FFN blocks");
  Check(BlocksWhere(
            c,
            [](const auto& b) {
              return b.kind.feed == decoder::FeedForward::Experts;
            }).size() == 28,
        "28 MoE blocks");
  // Sublayers: dense FFNs at 1, 3, 69, 71; MoE at the mixer's index.
  Check(c.blocks[0].mixer_layer == 0 && c.blocks[0].ffn_layer == 1 &&
            c.blocks[1].ffn_layer == 3 && c.blocks[38].ffn_layer == 69 &&
            c.blocks[39].mixer_layer == 70 && c.blocks[39].ffn_layer == 71,
        "dense FFN sublayers");
  Check(c.blocks[2].mixer_layer == 4 && c.blocks[3].mixer_layer == 5 &&
            c.blocks[3].kind.feed == decoder::FeedForward::Experts &&
            c.blocks[3].ffn_layer == 5 && c.blocks[4].mixer_layer == 7 &&
            c.blocks[4].ffn_layer == 7,
        "MoE tensors at the mixer sublayer");
}

// The shared decoder definition carries the irregular block list: 32 GDP and
// 8 attention mixers, 28 expert, 4 dense and 8 absent feed-forward blocks,
// all over the wide residual. The trunk lowers exactly the 72 sublayers.
void DecoderPlan() {
  const auto c = m5::Config::Parse(Fixture());
  const auto d = c.Decoder();
  Check(d.residual == decoder::Residual::Wide && d.Count() == 40 &&
            d.AttentionBefore(40) == 8 && d.RecurrentBefore(40) == 32 &&
            d.AttentionBefore(12) == 2 && d.RecurrentBefore(12) == 10 &&
            d.StateLayers(false) ==
                std::vector<unsigned>{3, 7, 12, 17, 22, 27, 32, 36},
        "decoder layer kinds");
  const auto plan = decoder::TrunkPlan(d);
  const auto& launches = plan.graph.launches;
  Check(plan.boundaries.size() == 40 && launches.size() == c.sublayers,
        "one launch per sublayer");
  const decoder::Buffer shortcut{"shortcut input"};
  const auto has = [](const auto& slots, const decoder::Buffer& slot) {
    return std::ranges::find(slots, slot) != slots.end();
  };
  for (unsigned b = 0; b < 40; ++b) {
    const auto& block = c.blocks[b];
    const auto layer = d.At(b);
    const auto first = plan.boundaries[b];
    const auto end = b + 1 < 40 ? plan.boundaries[b + 1] : launches.size();
    const bool feed = block.kind.feed != decoder::FeedForward::None;
    const bool experts = block.kind.feed == decoder::FeedForward::Experts;
    const auto& mixer = launches[first];
    Check(layer.ordinal == b &&
              layer.mixer.recurrent == block.kind.mixer.recurrent &&
              layer.feed.operation == block.kind.feed &&
              layer.feed.residual == decoder::Residual::Wide &&
              end - first == 1 + feed && mixer.layer == b &&
              mixer.kernel ==
                  (block.kind.mixer.recurrent ? "recurrent" : "attention") &&
              has(mixer.writes, shortcut) == experts,
          "block " + std::to_string(b) + " mixer");
    if (feed)
      Check(launches[first + 1].kernel == "feed forward" &&
                launches[first + 1].layer == b &&
                has(launches[first + 1].reads, shortcut) == experts,
            "block " + std::to_string(b) + " feed-forward");
  }
  // Every slot is written before it is read, in the format its reader takes.
  const gufo::core::plan::Kernel run =
      [](void*, const gufo::core::plan::BoundLaunch&) { return true; };
  Check(gufo::core::plan::BuildPlan(
            plan.graph,
            {{"recurrent", run}, {"attention", run}, {"feed forward", run}})
                .size() == launches.size(),
        "wide trunk binds");
  try {
    (void)decoder::TrunkPlan<decoder::FeedOutput::Deferred>(d);
    Check(false, "deferred expert output needs hyper-connection lanes");
  } catch (const std::invalid_argument&) {
  }
}

template<class Edit>
void RejectsEdit(Edit edit, const std::string& reason,
                 const std::string& what) {
  auto params = Fixture();
  edit(params);
  Rejects([&] { (void)m5::Config::Parse(params); }, reason, what);
}

void Rejections() {
  RejectsEdit([](Value& p) { p["surprise"] = 1; },
              "unknown configuration field surprise", "unknown top-level key");
  RejectsEdit([](Value& p) { p["moe"]["surprise"] = true; },
              "unknown configuration field surprise", "unknown MoE key");
  RejectsEdit([](Value& p) { p["gdp"]["decay"]["lower_bound"] = -5.0; },
              "unsupported configuration value lower_bound",
              "decay lower bound");
  RejectsEdit([](Value& p) { p["tied_embeddings"] = true; },
              "unsupported configuration value tied_embeddings",
              "tied embeddings");
  RejectsEdit([](Value& p) { p["n_layers"] = 71; }, "has 72 sublayers",
              "pattern length");
  for (const char* bad : {"-M", "MEE", "M-E", "MX", "M--"}) {
    Rejects([&] { (void)m5::ParsePattern(bad); }, "hybrid_layer_pattern",
            std::string("pattern ") + bad);
  }
  RejectsEdit(
      [](Value& p) {
        auto text = p["hybrid_layer_pattern"].str();
        text[1] = 'E';
        text[2] = 'E';
        p["hybrid_layer_pattern"] = text;
      },
      "hybrid_layer_pattern", "FFN after FFN in params");
  const auto sharing = [](Value& p, std::size_t sublayer,
                          const std::string& mode) {
    auto text = p["dsa"]["sharing"].str();
    std::size_t at = 0;
    for (std::size_t i = 0; i < sublayer; ++i)
      at = text.find(',', at) + 1;
    text.replace(at, text.find(',', at) - at, mode);
    p["dsa"]["sharing"] = text;
  };
  RejectsEdit([&](Value& p) { sharing(p, 5, "shared"); },
              "\"shared\" (reusing another layer's selection) is not "
              "implemented at sublayer 5",
              "shared indexer");
  RejectsEdit([&](Value& p) { sharing(p, 5, "off"); },
              "\"off\" (dense attention", "attention without indexer");
  RejectsEdit([&](Value& p) { sharing(p, 4, "full"); },
              "which has no attention mixer", "indexer on a GDP sublayer");
  RejectsEdit([&](Value& p) { sharing(p, 0, "partial"); },
              "unknown dsa.sharing mode", "unknown sharing mode");
  RejectsEdit([](Value& p) { p["dsa"]["sharing"] = "full,off"; },
              "dsa.sharing lists 2 sublayers", "sharing length");
  RejectsEdit([](Value& p) { p["gdp"]["n_v_heads"] = 12; },
              "n_v_heads must equal", "GDP head mismatch");
  RejectsEdit([](Value& p) { p["quantization"]["block_size_in"] = 7; },
              "whole quantization blocks", "MXFP8 block divisibility");
  RejectsEdit([](Value& p) { p["moe"]["expert_latent_dim"] = 100; },
              "whole 256-value runs", "MXFP4 block divisibility");
  RejectsEdit([](Value& p) { p["moe"]["expert_latent_dim"] = 96; },
              "whole 256-value runs", "MXFP4 run divisibility");
  RejectsEdit([](Value& p) { p["moe"]["num_experts_per_tok"] = 513; },
              "invalid configuration field num_experts_per_tok",
              "top-k above expert count");
  RejectsEdit([](Value& p) { p["mtp"]["n_layers"] = 2; },
              "more than one module is not implemented", "MTP stack");
  RejectsEdit(
      [](Value& p) { p["converted"]["PackMxfp4RoutedExperts"] = false; },
      "PackMxfp4RoutedExperts", "unpacked experts");
  RejectsEdit([](Value& p) { p["vision_encoder"]["image_token_id"] = 262144; },
              "invalid configuration field image_token_id",
              "image token outside the vocabulary");

  RejectsEdit([](Value& p) { p["vision_encoder"]["num_channels"] = 4; }, "RGB",
              "non-RGB input");
  RejectsEdit([](Value& p) { p["vision_encoder"]["spatial_merge_size"] = 3; },
              "patch grid", "incomplete merge group");
  RejectsEdit([](Value& p) { p["vision_encoder"]["image_end_token_id"] = 10; },
              "distinct", "ambiguous image delimiters");

  // Optional towers.
  auto params = Fixture();
  params["vision_encoder"] = nullptr;
  params["mtp"] = nullptr;
  params["quantization"] = nullptr;
  const auto c = m5::Config::Parse(params);
  Check(!c.vision && !c.mtp && !c.quantization, "absent optional blocks");
}

}  // namespace

int main() {
  try {
    ImageGeometry();
    ReleasedConfig();
    DecoderPlan();
    Rejections();
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << "\n";
    return 1;
  }
  return failures ? 1 : 0;
}
