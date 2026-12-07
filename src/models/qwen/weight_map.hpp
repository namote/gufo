#pragma once

#include <initializer_list>
#include <string_view>

#include "src/models/qwen/state.hpp"

namespace gufo::models::qwen {

/// GGUF names in lookup order, expected number of elements, row width (zero
/// for F32 parameters), and the optional folded input group.
struct LayerWeight {
  QwenTensorRef QwenLayerWeights::* member;
  std::initializer_list<std::string_view> names;
  std::size_t elements;
  std::size_t row = 0;
  std::string_view rotation = {};
};

template<class Visit>
void VisitLayerWeights(const ModelConfig& c, bool full, Visit visit) {
  using W = QwenLayerWeights;
  const std::size_t hidden = c.hidden_size, ff = c.intermediate_size;
  visit(LayerWeight{
      &W::attn_norm, {"attn_norm.weight", "input_norm.weight"}, hidden});
  visit(LayerWeight{&W::ffn_norm,
                    {"ffn_norm.weight", "post_attention_norm.weight",
                     "attn_post_norm.weight"},
                    hidden});
  if (full) {
    const std::size_t q = c.AttentionSize(),
                      kv = std::size_t{c.num_key_value_heads} * c.head_dim;
    visit(LayerWeight{&W::attn_q,
                      {"attn_q.weight", "wq.weight"},
                      2 * q * hidden,
                      hidden,
                      "attn_in"});
    visit(LayerWeight{&W::attn_k,
                      {"attn_k.weight", "wk.weight"},
                      kv * hidden,
                      hidden,
                      "attn_in"});
    visit(LayerWeight{&W::attn_v,
                      {"attn_v.weight", "wv.weight"},
                      kv * hidden,
                      hidden,
                      "attn_in"});
    visit(LayerWeight{&W::attn_output,
                      {"attn_output.weight", "attn_out.weight", "wo.weight"},
                      hidden * q,
                      q,
                      "attn_out_in"});
    visit(LayerWeight{&W::attn_q_norm, {"attn_q_norm.weight"}, c.head_dim});
    visit(LayerWeight{&W::attn_k_norm, {"attn_k_norm.weight"}, c.head_dim});
  } else {
    const std::size_t qkv = c.SsmQkvSize(), inner = c.ssm_inner_size,
                      rank = c.ssm_time_step_rank;
    visit(LayerWeight{&W::attn_qkv,
                      {"attn_qkv.weight", "wqkv.weight"},
                      qkv * hidden,
                      hidden,
                      "attn_in"});
    visit(LayerWeight{&W::attn_gate,
                      {"attn_gate.weight", "wqkv_gate.weight"},
                      inner * hidden,
                      hidden,
                      "attn_in"});
    visit(LayerWeight{
        &W::ssm_out, {"ssm_out.weight"}, hidden * inner, inner, "ssm_out_in"});
    visit(LayerWeight{&W::ssm_a, {"ssm_a", "ssm_a.weight"}, rank});
    visit(LayerWeight{&W::ssm_conv1d,
                      {"ssm_conv1d.weight", "ssm_conv1d"},
                      qkv * c.ssm_conv_kernel});
    visit(LayerWeight{
        &W::ssm_dt, {"ssm_dt.bias", "ssm_dt.weight", "ssm_dt"}, rank});
    visit(LayerWeight{
        &W::ssm_alpha, {"ssm_alpha.weight"}, rank * hidden, hidden});
    visit(
        LayerWeight{&W::ssm_beta, {"ssm_beta.weight"}, rank * hidden, hidden});
    visit(LayerWeight{&W::ssm_norm, {"ssm_norm.weight"}, c.SsmValueSize()});
  }
  visit(LayerWeight{
      &W::ffn_gate, {"ffn_gate.weight"}, ff * hidden, hidden, "ffn_in"});
  visit(LayerWeight{
      &W::ffn_up, {"ffn_up.weight"}, ff * hidden, hidden, "ffn_in"});
  visit(LayerWeight{
      &W::ffn_down, {"ffn_down.weight"}, hidden * ff, ff, "ffn_down_in"});
}

/// An embedded prediction block adds four weights to a full attention layer.
template<class Weights, class Visit>
void VisitPredictionWeights(Weights& weights, Visit visit) {
  const auto hidden = std::size_t{weights.config.hidden_size};
  visit(weights.embedding_norm, "nextn.enorm.weight", hidden, 0);
  visit(weights.hidden_norm, "nextn.hnorm.weight", hidden, 0);
  visit(weights.fusion_projection, "nextn.eh_proj.weight", 2 * hidden * hidden,
        2 * hidden);
  visit(weights.shared_head_norm, "nextn.shared_head_norm.weight", hidden, 0);
  VisitLayerWeights(weights.config, true, [&](const LayerWeight& field) {
    const auto name = field.member == &QwenLayerWeights::ffn_norm
                          ? "post_attention_norm.weight"
                          : *field.names.begin();
    visit(weights.layer.*field.member, name, field.elements, field.row);
  });
}

}  // namespace gufo::models::qwen
