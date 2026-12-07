#pragma once

#include "src/models/qwen/dflash_weights.hpp"

namespace gufo::speculative {

/// Shapes use Hugging Face order, with the contiguous dimension last.
template<class Bind>
void BindDraftWeights(QwenDFlashWeights& weights, bool gguf, Bind bind) {
  const auto& c = weights.config;
  const auto& d = weights.dflash_config;
  const std::size_t hidden = c.hidden_size, ff = c.intermediate_size;
  const std::size_t attention = c.AttentionSize();
  const std::size_t kv = std::size_t{c.num_key_value_heads} * c.head_dim;
  const std::size_t dynamic =
      std::size_t{2} * d.conv_kernel_size * (hidden / d.conv_group_size);
  const std::size_t vocab = c.vocab_size, rank = d.selector_rank;
  std::string prefix;
  using Role = core::weights::UploadRole;
  const auto field = [&](models::QwenTensorRef& ref, const char* g,
                         const char* hf,
                         std::initializer_list<std::size_t> shape, Role role) {
    bind(ref, prefix + (gguf ? g : hf), shape, role);
  };
  field(weights.selector_predecessor, "selector_predecessor.weight",
        "candidate_selector.predecessor_codebook", {vocab, rank},
        Role::kSelectorBf16);
  field(weights.selector_successor, "selector_successor.weight",
        "candidate_selector.successor_codebook", {vocab, rank},
        Role::kSelectorBf16);
  field(weights.selector_hidden, "selector_hidden.weight",
        "candidate_selector.hidden_projection.weight", {rank, hidden},
        Role::kSelectorMatrix);
  field(weights.fc_projection, "fc.weight", "fc.weight",
        {hidden, d.target_layer_ids.size() * hidden}, Role::kSelectorBf16);
  field(weights.fc_norm, "enc.output_norm.weight", "hidden_norm.weight",
        {hidden}, Role::kWidenBf16);
  field(weights.output_norm, "output_norm.weight", "norm.weight", {hidden},
        Role::kWidenBf16);
  weights.layers.resize(d.num_layers);
  for (std::size_t i = 0; i < weights.layers.size(); ++i) {
    prefix = (gguf ? "blk." : "layers.") + std::to_string(i) + ".";
    auto& layer = weights.layers[i];
    auto& t = layer.transformer;
    t.is_full_attention = true;
    field(t.attn_norm, "attn_norm.weight", "input_layernorm.weight", {hidden},
          Role::kWidenBf16);
    field(t.attn_q, "attn_q.weight", "self_attn.q_proj.weight",
          {attention, hidden}, Role::kSelectorMatrix);
    field(t.attn_k, "attn_k.weight", "self_attn.k_proj.weight", {kv, hidden},
          Role::kSelectorBf16);
    field(t.attn_v, "attn_v.weight", "self_attn.v_proj.weight", {kv, hidden},
          Role::kSelectorBf16);
    field(t.attn_output, "attn_output.weight", "self_attn.o_proj.weight",
          {hidden, attention}, Role::kSelectorMatrix);
    field(t.attn_q_norm, "attn_q_norm.weight", "self_attn.q_norm.weight",
          {c.head_dim}, Role::kWidenBf16);
    field(t.attn_k_norm, "attn_k_norm.weight", "self_attn.k_norm.weight",
          {c.head_dim}, Role::kWidenBf16);
    field(t.ffn_norm, "ffn_norm.weight", "post_attention_layernorm.weight",
          {hidden}, Role::kWidenBf16);
    field(t.ffn_gate, "ffn_gate.weight", "mlp.gate_proj.weight", {ff, hidden},
          Role::kSelectorMatrix);
    field(t.ffn_up, "ffn_up.weight", "mlp.up_proj.weight", {ff, hidden},
          Role::kSelectorMatrix);
    field(t.ffn_down, "ffn_down.weight", "mlp.down_proj.weight", {hidden, ff},
          Role::kSelectorMatrix);
    field(layer.attention_conv_base, "attn_conv_base",
          "attention_conv.base_kernel", {2, d.conv_kernel_size, hidden},
          Role::kWidenBf16);
    field(layer.attention_conv_projection, "attn_conv_proj.weight",
          "attention_conv.kernel_projection.weight", {dynamic, hidden},
          Role::kSelectorMatrix);
    field(layer.ffn_conv_base, "ffn_conv_base", "mlp_conv.base_kernel",
          {2, d.conv_kernel_size, hidden}, Role::kWidenBf16);
    field(layer.ffn_conv_projection, "ffn_conv_proj.weight",
          "mlp_conv.kernel_projection.weight", {dynamic, hidden},
          Role::kSelectorMatrix);
  }
}

}  // namespace gufo::speculative
