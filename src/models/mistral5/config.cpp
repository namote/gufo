#include "src/models/mistral5/config.hpp"

#include <limits>
#include <stdexcept>
#include <string_view>

#include "src/core/config_schema.hpp"
#include "src/kernels/rocm/moe/shape.hpp"

namespace gufo::models::mistral5 {
namespace {

using config::Field;
using config::Object;

[[noreturn]] void Fail(const std::string& what) {
  throw std::runtime_error("Mistral 5 params.json: " + what);
}

void Check(bool ok, const char* what) {
  if (!ok)
    Fail(what);
}

// The keys every `dsa` object carries; `sharing` is read by the caller.
Indexer ReadIndexer(Object& d) {
  Indexer x;
  x.top_k = d.UInt(Field::Uint("topk", 1));
  x.heads = d.UInt(Field::Uint("n_heads", 1));
  x.head_dim = d.UInt(Field::Uint("head_dim", 1));
  x.norm_eps = static_cast<float>(d.Number(Field::Real("norm_eps", 0, 1)));
  Check(x.norm_eps > 0, "dsa.norm_eps must be positive");
  // The indexer is position-free and uses the plain score.
  d.Require("rope_head_dim", 0);
  d.Require("match_nope", true);
  d.Require("ssmax_scaling", false);
  x.fp8_keys = d.Boolean("fp8_indexer");
  x.fp8_kv_cache = d.Boolean("fp8_kv_cache");
  return x;
}

// One mode per sublayer: "full" on each attention mixer, "off" elsewhere.
void ReadSharing(const json::Value& value, const std::vector<Block>& blocks,
                 std::uint32_t sublayers) {
  const std::string_view text = value.require_string();
  std::vector<std::string_view> modes;
  for (std::size_t at = 0;;) {
    const auto comma = text.find(',', at);
    modes.push_back(text.substr(at, comma - at));
    if (comma == std::string_view::npos)
      break;
    at = comma + 1;
  }
  if (modes.size() != sublayers)
    Fail("dsa.sharing lists " + std::to_string(modes.size()) +
         " sublayers, the pattern has " + std::to_string(sublayers));
  std::vector<bool> attention(sublayers);
  for (const auto& block : blocks)
    attention[block.mixer_layer] = !block.kind.mixer.recurrent;
  for (std::uint32_t i = 0; i < sublayers; ++i) {
    const auto mode = modes[i];
    const auto where = " at sublayer " + std::to_string(i);
    if (mode != "full" && mode != "shared" && mode != "off")
      Fail("unknown dsa.sharing mode \"" + std::string(mode) + "\"" + where);
    if (!attention[i] && mode != "off")
      Fail("dsa.sharing \"" + std::string(mode) + "\"" + where +
           ", which has no attention mixer");
    if (attention[i] && mode == "shared")
      Fail(
          "dsa.sharing \"shared\" (reusing another layer's selection) is "
          "not implemented" +
          where);
    if (attention[i] && mode == "off")
      Fail(
          "dsa.sharing \"off\" (dense attention without an indexer) is not "
          "implemented" +
          where);
  }
}

Moe ReadMoe(Object& m) {
  Moe moe;
  moe.experts = m.UInt(Field::Uint("num_experts", 1));
  moe.experts_per_token =
      m.UInt(Field::Uint("num_experts_per_tok", 1, moe.experts));
  moe.expert_hidden = m.UInt(Field::Uint("expert_hidden_dim", 1));
  moe.latent_dim = m.UInt(Field::Uint("expert_latent_dim", 1));
  moe.routed_scale =
      static_cast<float>(m.Number(Field::Real("routed_scale", 0)));
  Check(moe.routed_scale > 0, "moe.routed_scale must be positive");
  Check(hip::moe::Mxfp4RowShape(moe.latent_dim) &&
            hip::moe::Mxfp4RowShape(moe.expert_hidden),
        "MXFP4 expert inputs must be whole 256-value runs");
  // Parallel layout of training and serving; no effect on the math.
  m.Optional(Field::Uint("expert_parallel", 1));
  m.Optional(Field::Uint("expert_model_parallel", 1));
  m.Require("first_k_dense_replace", 0);
  m.Require("route_every_n", 1);
  m.Require("num_expert_groups", 1);
  m.Require("num_expert_groups_per_tok", 1);
  m.Require("num_shared_experts", 1);
  m.Require("expert_latent_rms_norm", true);
  m.Require("shortcut_moe_pos1", true);
  m.Require("experts_fake_quant", "mxfp4");
  m.Require("renorm_strategy", "NORMALIZED_SIGMOID");
  m.Require("use_load_balancing_bias", true);
  m.Require("router_bias_space", "score");
  m.CheckKeys();
  return moe;
}

Gdp ReadGdp(Object& g) {
  Gdp gdp;
  gdp.heads = g.UInt(Field::Uint("n_qk_heads", 1));
  Check(g.UInt(Field::Uint("n_v_heads", 1)) == gdp.heads,
        "gdp.n_v_heads must equal gdp.n_qk_heads");
  gdp.qk_head_dim = g.UInt(Field::Uint("qk_head_dim", 1));
  gdp.v_head_dim = g.UInt(Field::Uint("v_head_dim", 1));
  gdp.conv_kernel = g.UInt(Field::Uint("conv_kernel_size", 1));
  gdp.householder = g.UInt(Field::Uint("num_householder", 1));
  g.Require("output_gate", "mamba2");
  Object decay(g.Member("decay"));
  decay.Require("activation", "softplus");
  decay.Require("lower_bound", nullptr);
  decay.CheckKeys();
  g.CheckKeys();
  return gdp;
}

WideResidual ReadResidual(Object& r) {
  r.Require("residual_discount", nullptr);
  Object wide(r.Member("wide_residual"));
  WideResidual out;
  out.streams = wide.UInt(Field::Uint("num_residuals", 1));
  wide.Require("wide_embedding", false);
  // Training-time initial value of the write logits.
  wide.Optional(Field::Real("write_init_scale"));
  Object retention(wide.Member("retention"));
  out.max_forget =
      static_cast<float>(retention.Number(Field::Real("max_forget", 0, 1)));
  // Training-time initial retention.
  retention.Optional(Field::Real("init", 0, 1));
  retention.CheckKeys();
  wide.CheckKeys();
  r.CheckKeys();
  return out;
}

Quantization ReadQuantization(Object& q) {
  Quantization out;
  q.Require("qformat_weight", "fp8_e4m3");
  q.Require("qscheme_weight", "BLOCK");
  q.Require("use_ue8m0_for_qscales", true);
  q.Require("block_size_out", 1);
  out.block_in = q.UInt(Field::Uint("block_size_in", 1));
  // Activations are quantized per token with dynamic scales; the checkpoint
  // carries no activation scales.
  q.Require("qformat_act", "fp8_e4m3");
  q.Require("qscheme_act", "BLOCK");
  q.Require("qdynamic_act", true);
  // MLA's kv_a projection; this architecture has none.
  q.Require("quantize_kv_a", false);
  out.attention_projections = q.Boolean("quantize_attn_projections");
  out.indexer_q_projection = q.Boolean("quantize_indexer_q_projection");
  q.CheckKeys();
  return out;
}

Vision ReadVision(Object& v, std::uint32_t vocab) {
  Vision out;
  out.hidden = v.UInt(Field::Uint("hidden_size", 1));
  out.intermediate = v.UInt(Field::Uint("intermediate_size", 1));
  out.layers = v.UInt(Field::Uint("num_hidden_layers", 1));
  out.heads = v.UInt(Field::Uint("num_attention_heads", 1));
  out.channels = v.UInt(Field::Uint("num_channels", 1));
  out.patch = v.UInt(Field::Uint("patch_size", 1));
  out.image_size = v.UInt(Field::Uint("image_size", 1));
  out.max_image_size = v.UInt(Field::Uint("max_image_size", 1));
  out.merge = v.UInt(Field::Uint("spatial_merge_size", 1));
  out.rope_theta = static_cast<float>(v.Number(config::rope_theta));
  out.image_token = v.UInt(Field::Uint("image_token_id", 0, vocab - 1));
  out.image_break_token =
      v.UInt(Field::Uint("image_break_token_id", 0, vocab - 1));
  out.image_end_token = v.UInt(Field::Uint("image_end_token_id", 0, vocab - 1));
  v.Require("mm_projector_id", "patch_merge");
  v.Require("add_pre_mm_projector_layer_norm", true);
  v.Require("adapter_bias", false);
  v.Require("projector_gelu_tanh_approximate", true);
  v.CheckKeys();
  Check(out.channels == 3, "vision input must be RGB");
  const auto stride = std::uint64_t{out.patch} * out.merge;
  Check(out.max_image_size % stride == 0 && out.image_size % stride == 0 &&
            out.image_size <= out.max_image_size &&
            std::uint64_t{out.max_image_size} * out.max_image_size <=
                std::numeric_limits<std::uint32_t>::max() / out.channels &&
            std::uint64_t{out.merge} * out.merge <=
                std::numeric_limits<std::uint32_t>::max() / out.hidden,
        "invalid vision patch grid");
  Check(out.image_token != out.image_break_token &&
            out.image_token != out.image_end_token &&
            out.image_break_token != out.image_end_token,
        "image tokens must be distinct");
  // 2D RoPE splits each head's frequencies between height and width.
  Check(out.hidden % out.heads == 0 && (out.hidden / out.heads) % 4 == 0,
        "vision head width must be a multiple of 4");
  return out;
}

}  // namespace

std::vector<Block> ParsePattern(std::string_view pattern) {
  std::vector<Block> blocks;
  for (std::uint32_t i = 0; i < pattern.size(); ++i) {
    const char c = pattern[i];
    if (c == 'M' || c == '*') {
      blocks.push_back({{{c == 'M'}, FeedForward::None}, i, i});
      continue;
    }
    if (c != 'E' && c != '-')
      Fail(std::string("hybrid_layer_pattern has unknown sublayer '") + c +
           "'");
    if (blocks.empty() || blocks.back().kind.feed != FeedForward::None ||
        blocks.back().mixer_layer + 1 != i)
      Fail("hybrid_layer_pattern has an FFN without a preceding mixer at " +
           std::to_string(i));
    auto& block = blocks.back();
    block.kind.feed = c == 'E' ? FeedForward::Experts : FeedForward::Dense;
    block.ffn_layer = c == 'E' ? block.mixer_layer : i;
  }
  if (blocks.empty())
    Fail("hybrid_layer_pattern is empty");
  return blocks;
}

families::decoder::Definition Config::Decoder() const {
  families::decoder::LayerKinds kinds;
  for (const auto& block : blocks)
    kinds.kinds.push_back(block.kind);
  return {families::decoder::Residual::Wide, std::move(kinds)};
}

Config Config::Parse(const json::Value& params) {
  Object p(params);
  Config c;
  c.hidden = p.UInt(Field::Uint("dim", 1));
  c.sublayers = p.UInt(Field::Uint("n_layers", 1));
  c.vocab = p.UInt(Field::Uint("vocab_size", 1));
  c.max_positions = p.UInt(Field::Uint("max_position_embeddings", 1));
  c.dense_hidden = p.UInt(Field::Uint("hidden_dim", 1));
  c.norm_eps = static_cast<float>(p.Number(Field::Real("norm_eps", 0, 1)));
  Check(c.norm_eps > 0, "norm_eps must be positive");
  c.attention.heads = p.UInt(Field::Uint("n_heads", 1));
  c.attention.kv_heads = p.UInt(Field::Uint("n_kv_heads", 1));
  c.attention.head_dim = p.UInt(Field::Uint("head_dim", 1));
  config::CheckAttention(c.attention.heads, c.attention.kv_heads,
                         c.attention.head_dim);
  // Every attention layer is NoPE, so the rotary base is never applied.
  p.Optional(config::rope_theta);
  p.Require("nope", "nope");
  p.Require("tied_embeddings", false);
  // Features of other Mistral architectures, absent here.
  for (const char* key :
       {"ragged_attention", "softmax_tanh_gating", "llama_4_scaling",
        "q_lora_rank", "qk_rope_head_dim", "qk_nope_head_dim", "kv_lora_rank",
        "v_head_dim", "yarn", "kv_sharing"})
    p.Require(key, nullptr);
  p.Require("ssmax_scaling", false);
  p.Require("lerope", false);
  p.Require("layer_naming_convention", "megatron");
  p.Require("ffn_type", "squared_relu");
  c.activation_clamp = static_cast<float>(
      p.Number(Field::Real("squared_relu_tanh_clamp_scale", 0)));
  Check(c.activation_clamp > 0,
        "squared_relu_tanh_clamp_scale must be positive");
  c.logits_fp32 = p.Boolean("unemb_logits_in_fp32");

  c.pattern = p.String("hybrid_layer_pattern");
  if (c.pattern.size() != c.sublayers)
    Fail("hybrid_layer_pattern has " + std::to_string(c.pattern.size()) +
         " sublayers, n_layers is " + std::to_string(c.sublayers));
  c.blocks = ParsePattern(c.pattern);

  Object dsa(p.Member("dsa"));
  c.attention.indexer = ReadIndexer(dsa);
  ReadSharing(dsa.Member("sharing"), c.blocks, c.sublayers);
  dsa.CheckKeys();

  Object moe(p.Member("moe"));
  c.moe = ReadMoe(moe);
  Object gdp(p.Member("gdp"));
  c.gdp = ReadGdp(gdp);
  Object residual(p.Member("residual"));
  c.residual = ReadResidual(residual);

  if (const auto* q = p.find("quantization"); q && !q->is_null()) {
    Object quantization(*q);
    c.quantization = ReadQuantization(quantization);
    const auto block = c.quantization->block_in;
    Check(c.hidden % block == 0 && c.dense_hidden % block == 0 &&
              c.moe.expert_hidden % block == 0 &&
              (c.attention.heads * c.attention.head_dim) % block == 0,
          "MXFP8 linear inputs must be whole quantization blocks");
  }
  // Only packed MXFP4 routed experts are stored.
  Object converted(p.Member("converted"));
  converted.Require("PackMxfp4RoutedExperts", true);
  converted.CheckKeys();

  if (const auto* m = p.find("mtp"); m && !m->is_null()) {
    Object mtp(*m);
    Mtp out;
    out.layers = mtp.UInt(Field::Uint("n_layers", 1));
    if (out.layers != 1)
      Fail("an MTP stack of more than one module is not implemented");
    out.depth = mtp.UInt(Field::Uint("depth", 1));
    for (const char* key : {"ragged_attention", "dspark"})
      mtp.Require(key, nullptr);
    // The module reads the trunk's final hidden state.
    mtp.Require("target_activation_layers", "-1");
    mtp.Require("norm_strategy", "megatron");
    mtp.Require("is_moe", true);
    mtp.Require("nope", "nope");
    mtp.Require("shortcut_moe", true);
    Object mdsa(mtp.Member("dsa"));
    out.indexer = ReadIndexer(mdsa);
    // The module's single attention layer has its own indexer.
    mdsa.Require("sharing", nullptr);
    mdsa.CheckKeys();
    mtp.CheckKeys();
    c.mtp = out;
  }
  if (const auto* v = p.find("vision_encoder"); v && !v->is_null()) {
    Object vision(*v);
    c.vision = ReadVision(vision, c.vocab);
  }
  p.CheckKeys();
  return c;
}

}  // namespace gufo::models::mistral5
