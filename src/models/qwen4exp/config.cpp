#include "src/models/qwen4exp/config.hpp"

#include <algorithm>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "src/core/gguf_config_schema.hpp"
#include "src/kernels/rocm/kv/kvarn_shape.hpp"
#include "src/kernels/rocm/recurrent/shape.hpp"

namespace gufo::models::qwen4exp {
namespace {

constexpr std::string_view kArchitecture = "qwen4exp";

/// The profile whose dimensions (ProfileTraits::dims) equal `c`'s.
std::optional<Profile> MatchProfile(const Config& c) {
  return qwen4exp::MatchProfile(
      ProfileDims{.layers = c.num_layers,
                  .hidden = c.hidden_size,
                  .hc_low_rank = c.hc_low_rank,
                  .heads = c.num_heads,
                  .ssm_v_heads = c.ssm_num_v_heads,
                  .experts = c.num_experts,
                  .experts_used = c.num_experts_used,
                  .expert_ff = c.expert_ff,
                  .shared_expert_ff = c.shared_expert_ff,
                  .ple_head_dim = c.ple_head_dim},
      c.ple_layer >= 0);
}

}  // namespace

std::optional<Config> Config::FromGguf(const core::GgufReader& gguf,
                                       bool require_trunk,
                                       std::string* error_msg) try {
  namespace cfg = gufo::config;
  namespace gg = cfg::gguf;
  gg::Reader r(gguf, kArchitecture);
  if (gguf.GetMetadataString("general.architecture") != kArchitecture) {
    throw std::runtime_error("GGUF architecture is not qwen4exp");
  }

  Config c;
  c.num_layers_all = r.UInt(cfg::num_hidden_layers);
  c.nextn_layers = r.Optional(gg::mtp, 0U);
  if (c.nextn_layers >= c.num_layers_all)
    throw std::runtime_error("nextn_predict_layers must be below block_count");
  c.num_layers = c.num_layers_all - c.nextn_layers;
  r.Decoder({c.hidden_size, c.context_length, c.num_heads, c.num_kv_heads,
             c.full_attention_interval, c.ssm_conv_kernel, c.ssm_head_dim,
             c.ssm_num_k_heads, c.ssm_num_v_heads, c.ssm_inner_size},
            true);
  r.Read({{cfg::rms_norm_eps, &c.rms_eps},
          {cfg::rope_theta, &c.rope_theta},
          {cfg::head_dim, &c.head_dim},
          {gg::rotary_dim, &c.rotary_dim},
          {"hyper_connection.count", &c.hc_count},
          {"hyper_connection.low_rank", &c.hc_low_rank},
          {"attention.indexer.head_count", &c.indexer_heads},
          {"attention.indexer.key_length", &c.indexer_head_dim},
          {"attention.indexer.top_k", &c.indexer_top_k},
          {cfg::num_experts, &c.num_experts},
          {cfg::num_experts_per_tok, &c.num_experts_used},
          {cfg::moe_intermediate_size, &c.expert_ff},
          {cfg::shared_expert_intermediate_size, &c.shared_expert_ff}});
  if (r.Optional(gg::value_dim, c.head_dim) != c.head_dim)
    throw std::runtime_error(
        "attention value length must match the supported key length");
  r.RecurrentLayers(c.num_layers_all, c.num_layers, c.full_attention_interval);
  constexpr std::array<std::uint32_t, 4> sections{11, 11, 10, 0};
  if (!std::ranges::equal(r.Array(gg::rope_sections), sections))
    throw std::runtime_error("unsupported mRoPE sections");
  c.rope_sections = sections;

  // All sparse layers use the same four-row index group. Older sidecars
  // mark the dedicated next-token predictor with a zero ratio.
  c.compress_ratio = 4;
  const auto ratios = r.Array("attention.compress_ratios");
  if (ratios.size() != c.num_layers_all)
    throw std::runtime_error(
        "attention.compress_ratios must describe every layer");
  for (std::size_t i = 0; i < ratios.size(); ++i) {
    if (i >= c.num_layers && ratios[i] == 0)
      continue;
    if (ratios[i] != (c.IsLinearLayer(i) ? 0U : c.compress_ratio))
      throw std::runtime_error(
          "unsupported attention compression ratio at layer " +
          std::to_string(i));
  }

  const auto ple = r.Array("ple.layers", false);
  if (!ple.empty()) {
    if (ple.size() != 1 || ple.front() >= c.num_layers ||
        ple.front() > INT32_MAX)
      throw std::runtime_error("expected one PLE layer inside the trunk");
    c.ple_layer = static_cast<std::int32_t>(ple.front());
    r.Read({{{"ple.ngram_size", 3, 3}, &c.ple_ngram_size},
            {{"ple.heads_per_ngram", 8, 8}, &c.ple_heads_per_ngram},
            {{"ple.conv_kernel", 4, 4}, &c.ple_conv_kernel},
            {{"ple.eos_token_id", 0}, &c.ple_eos_token},
            {"embedding_length_per_layer_input", &c.ple_head_dim}});
    c.ple_heads = (c.ple_ngram_size - 1) * c.ple_heads_per_ngram;
    const auto multipliers = r.Array("ple.layer_multipliers");
    const auto offsets = r.Array("ple.head_offsets");
    const auto vocab = r.Array("ple.head_vocab_sizes");
    if (multipliers.size() != c.ple_ngram_size ||
        offsets.size() != c.ple_heads || vocab.size() != c.ple_heads)
      throw std::runtime_error("PLE hash tables must match the head count");
    std::ranges::copy(multipliers, c.ple_multipliers.begin());
    for (std::uint32_t h = 0; h < c.ple_heads; ++h) {
      if (vocab[h] == 0 || vocab[h] > UINT32_MAX ||
          offsets[h] > UINT32_MAX - vocab[h])
        throw std::runtime_error(
            "PLE head range does not fit a 32-bit row index");
      c.ple_head_offsets[h] = static_cast<std::uint32_t>(offsets[h]);
      c.ple_head_vocab[h] = static_cast<std::uint32_t>(vocab[h]);
      c.ple_rows = std::max(c.ple_rows, offsets[h] + vocab[h]);
    }
  }
  if (r.Has("ple.image_token_id"))
    r.UInt({"ple.image_token_id", 0});
  if (r.Has("nextn_shared_target_tensors") &&
      r.Boolean("nextn_shared_target_tensors") && !c.nextn_layers)
    throw std::runtime_error("shared next-token tensors require an MTP layer");
  r.CheckKeys();

  // Structural limits of this runtime, not of the format.
  if (c.context_length > INT32_MAX || c.hc_count < 2 ||
      c.num_heads % c.num_kv_heads || c.rotary_dim == 0 || c.rotary_dim % 2 ||
      c.rotary_dim > c.head_dim || c.rotary_dim > c.indexer_head_dim ||
      c.ssm_num_v_heads % c.ssm_num_k_heads ||
      c.ssm_inner_size != std::uint64_t{c.ssm_head_dim} * c.ssm_num_v_heads ||
      c.num_experts_used > c.num_experts) {
    throw std::runtime_error(
        "qwen4exp metadata describes an unsupported shape");
  }
  // Satisfying divisibility alone does not make a shape executable. First
  // the structure every size profile shares, then the profile itself; whether
  // the kernels handle a profile is decided later
  // (ProfileTraits::kernels_qualified).
  if (c.nextn_layers > 1 || c.hc_count != 4 || c.full_attention_interval != 4 ||
      c.num_kv_heads != 2 || !hip::KvarnSupportsHeadDim(c.head_dim) ||
      c.rotary_dim != 64 || c.indexer_heads != 4 || c.indexer_head_dim != 128 ||
      c.indexer_top_k != 2048 ||
      c.ssm_conv_kernel != hip::recurrent::kSsmConvTaps ||
      !hip::recurrent::ResidentDeltaShape(c.ssm_head_dim, c.ssm_head_dim)) {
    throw std::runtime_error(
        "unsupported qwen4exp structure (shared geometry mismatch)");
  }
  const auto profile = MatchProfile(c);
  if (!profile) {
    throw std::runtime_error(
        "unsupported qwen4exp size profile: layers=" +
        std::to_string(c.num_layers) +
        " hidden=" + std::to_string(c.hidden_size) +
        " hc_low_rank=" + std::to_string(c.hc_low_rank) +
        " heads=" + std::to_string(c.num_heads) +
        " ssm_v_heads=" + std::to_string(c.ssm_num_v_heads) +
        " experts=" + std::to_string(c.num_experts) + "/" +
        std::to_string(c.num_experts_used) + " expert_ff=" +
        std::to_string(c.expert_ff) + "/" + std::to_string(c.shared_expert_ff) +
        " ple_head_dim=" + std::to_string(c.ple_head_dim));
  }
  c.profile = *profile;
  if (require_trunk) {
    if (c.num_layers == 0 || c.num_layers % c.full_attention_interval != 0) {
      throw std::runtime_error(
          "qwen4exp trunk layer count is not a multiple of the interval");
    }
    if (c.ple_layer >= 0 &&
        !c.IsLinearLayer(static_cast<std::uint32_t>(c.ple_layer))) {
      throw std::runtime_error("PLE layer must be a linear attention layer");
    }
  }
  return c;
} catch (const std::runtime_error& e) {
  if (error_msg)
    *error_msg = e.what();
  return std::nullopt;
}

}  // namespace gufo::models::qwen4exp
