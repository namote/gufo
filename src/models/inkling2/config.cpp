#include "src/models/inkling2/config.hpp"

#include "src/core/gguf_config_schema.hpp"
#include "src/kernels/rocm/residual/shape.hpp"

namespace gufo::models::inkling2 {

bool ParseConfig(const core::GgufReader& reader, Inkling2Config* out,
                 std::string* why) try {
  const auto arch = reader.GetMetadataString("general.architecture");
  if (!arch) {
    throw std::runtime_error("general.architecture is missing");
  }
  if (*arch != "inkling2_loop") {
    throw std::runtime_error("architecture '" + std::string(*arch) +
                             "' is not inkling2_loop");
  }
  Inkling2Config config;
  namespace cfg = gufo::config;
  namespace gg = cfg::gguf;
  gg::Reader c(reader, *arch);

  // `loop.varying` is absent from older conversions; only a true value
  // (variable pass count) is refused.
  if (c.Has("loop.varying") && c.Boolean("loop.varying"))
    throw std::runtime_error(
        "loop.varying is true; variable passes are not supported");
  config.n_phys = c.UInt(cfg::num_hidden_layers);
  c.Expect<std::uint32_t>(
      {{"loop.count", config.n_passes},
       {"loop.start", config.core_start},
       {"loop.end", config.core_end},
       {"loop.gate_rank", config.gate_rank},
       {cfg::max_position_embeddings, config.n_ctx_train},
       {cfg::hidden_size, config.n_embd},
       {cfg::intermediate_size, config.n_ff_expert},
       {cfg::moe_intermediate_size, config.n_ff_expert},
       {cfg::num_experts, config.n_expert},
       {cfg::num_experts_per_tok, config.n_expert_used},
       {cfg::vocab_size, config.n_vocab},
       {"vocab_size_unpadded", config.n_vocab_text},
       {cfg::head_dim, config.head_dim},
       {gg::value_dim, config.head_dim},
       {"attention.key_length_swa", config.head_dim},
       {"attention.value_length_swa", config.head_dim},
       {cfg::sliding_window, config.n_swa},
       {"attention.relative_length", config.rel_dim},
       {"attention.relative_extent", config.rel_extent},
       {"attention.log_scale_floor", config.log_scale_floor},
       {gg::rotary_dim, 0},
       {"shortconv.l_cache", config.conv_kernel},
       {"attn_res.block_size", config.attn_res_block}});
  c.Expect<float>(
      {{cfg::rms_norm_eps, config.rms_eps},
       {{"attention.qk_clip", 0}, config.qk_clip},
       {{"attention.relative_clip", 0}, config.rel_clip},
       {{"attention.log_scale_alpha", 0}, config.log_scale_alpha},
       {{"expert_weights_scale", 0}, config.expert_weights_scale},
       {{"activation.situ_beta", 0}, config.situ_beta},
       {{"activation.situ_linear_beta", 0}, config.situ_linear_beta},
       {{"final_logit_softcapping", 0}, config.logit_softcap}});
  if (config.n_phys <= config.core_end ||
      config.n_phys % config.attn_res_block ||
      config.n_phys > UINT32_MAX - (config.n_passes - 1) * config.CoreLen())
    throw std::runtime_error(
        c.Key(cfg::num_hidden_layers) +
        " is incompatible with the loop and residual groups");
  if (!gufo::hip::residual::AttentionMixStateShape(
          config.n_phys / config.attn_res_block + 1))
    throw std::runtime_error(c.Key(cfg::num_hidden_layers) +
                             " exceeds the residual mix state shape");
  // Per-layer arrays have one entry per physical block.
  const std::size_t entries = config.n_phys;
  constexpr auto pattern_field = gg::sliding_pattern;
  const auto per_layer = [&](gg::Field f) {
    auto values = c.Array(f);
    if (values.size() != entries)
      throw std::runtime_error(c.Key(f) + " has " +
                               std::to_string(values.size()) +
                               " entries, expected " + std::to_string(entries));
    return values;
  };
  for (auto [field, expected] :
       {std::pair{cfg::num_attention_heads, config.n_head},
        {cfg::num_key_value_heads, config.n_head_kv}})
    for (auto n : per_layer(field))
      if (n != expected)
        throw std::runtime_error(c.Key(field) + " holds " + std::to_string(n));
  const auto pattern = per_layer(pattern_field);
  c.CheckKeys();
  config.global_layer.resize(entries);
  for (std::size_t il = 0; il < entries; ++il) {
    const bool global =
        families::decoder::HybridLayers{config.n_phys, config.attn_res_block}
            .FullAttention(il);
    if (pattern[il] != (global ? 0U : 1U))
      throw std::runtime_error(c.Key(pattern_field) + " marks layer " +
                               std::to_string(il) +
                               (global ? " as sliding-window" : " as global"));
    config.global_layer[il] = global;
  }
  if (out != nullptr) {
    *out = config;
  }
  return true;
} catch (const std::runtime_error& e) {
  if (why)
    *why = e.what();
  return false;
}

}  // namespace gufo::models::inkling2
