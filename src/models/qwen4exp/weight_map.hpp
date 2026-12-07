#pragma once

#include "src/core/weights/encoding.hpp"
#include "src/models/qwen4exp/runtime/device_model.hpp"

namespace gufo::models::qwen4exp {

enum class NativeLayout {
  kProjection,
  kInputVProjection,
  kPlain,
  kWiden,
  kNormPlusOne,
  kQkvConv,
  kVHeads,
  kNegExpVHeads
};

struct LayerField {
  TensorRef LayerWeights::* member;
  rocm::DeviceTensor rocm::DeviceLayer::* destination;
  const char* gguf;
  const char* native;
  std::uint32_t cols, rows;
  core::weights::UploadRole role;
  NativeLayout layout;
  std::uint32_t experts = 1;
};

/// Operands with one source tensor per logical role. Combined/split
/// projections and HC mixers have their own layout-specific bindings.
template<class Visit>
void VisitLayerFields(const Config& c, bool linear, bool ple, bool nextn,
                      Visit visit) {
  using L = LayerWeights;
  using D = rocm::DeviceLayer;
  using Role = core::weights::UploadRole;
  using N = NativeLayout;
  const auto hidden = c.hidden_size, hc = c.HcDim();
  constexpr auto dense = Role::kDenseMatrix, f32 = Role::kFloatVector,
                 bank = Role::kRoutedExperts;
  if (linear) {
    visit(LayerField{&L::ssm_conv1d, &D::ssm_conv1d, "ssm_conv1d.weight",
                     "linear_attn.conv1d.weight", c.ssm_conv_kernel,
                     c.SsmConvChannels(), f32, N::kQkvConv});
    visit(LayerField{&L::ssm_dt, &D::ssm_dt, "ssm_dt.bias",
                     "linear_attn.dt_bias", c.ssm_num_v_heads, 1, f32,
                     N::kVHeads});
    visit(LayerField{&L::ssm_a, &D::ssm_a, "ssm_a", "linear_attn.A_log",
                     c.ssm_num_v_heads, 1, f32, N::kNegExpVHeads});
    visit(LayerField{&L::ssm_norm, &D::ssm_norm, "ssm_norm.weight",
                     "linear_attn.norm.weight", c.ssm_head_dim, 1, f32,
                     N::kWiden});
    visit(LayerField{&L::ssm_out, &D::ssm_out, "ssm_out.weight",
                     "linear_attn.out_proj", c.SsmValueDim(), hidden, dense,
                     N::kInputVProjection});
  } else {
    visit(LayerField{&L::attn_q, &D::attn_q, "attn_q.weight",
                     "self_attn.q_proj", hidden, 2 * c.AttentionQDim(), dense,
                     N::kProjection});
    visit(LayerField{&L::attn_k, &D::attn_k, "attn_k.weight",
                     "self_attn.k_proj", hidden, c.AttentionKvDim(), dense,
                     N::kProjection});
    visit(LayerField{&L::attn_v, &D::attn_v, "attn_v.weight",
                     "self_attn.v_proj", hidden, c.AttentionKvDim(), dense,
                     N::kProjection});
    visit(LayerField{&L::attn_out, &D::attn_out, "attn_output.weight",
                     "self_attn.o_proj", c.AttentionQDim(), hidden, dense,
                     N::kProjection});
    visit(LayerField{&L::attn_q_norm, &D::attn_q_norm, "attn_q_norm.weight",
                     "self_attn.q_norm.weight", c.head_dim, 1, f32,
                     N::kNormPlusOne});
    visit(LayerField{&L::attn_k_norm, &D::attn_k_norm, "attn_k_norm.weight",
                     "self_attn.k_norm.weight", c.head_dim, 1, f32,
                     N::kNormPlusOne});
    visit(LayerField{&L::indexer_q_norm, &D::indexer_q_norm,
                     "indexer.q_norm.weight",
                     "self_attn.indexer.q_layernorm.weight", c.indexer_head_dim,
                     1, f32, N::kNormPlusOne});
    visit(LayerField{&L::indexer_k_norm, &D::indexer_k_norm,
                     "indexer.k_norm.weight",
                     "self_attn.indexer.k_layernorm.weight", c.indexer_head_dim,
                     1, f32, N::kNormPlusOne});
  }
  if (ple) {
    visit(LayerField{&L::ple_key, &D::ple_key, "ple_key.weight",
                     "ple.key_proj.weight", c.PleEmbeddingDim(), hc, dense,
                     N::kPlain});
    visit(LayerField{&L::ple_value, &D::ple_value, "ple_value.weight",
                     "ple.value_proj.weight", c.PleEmbeddingDim(), hidden,
                     dense, N::kPlain});
    visit(LayerField{&L::ple_norm_key, &D::ple_norm_key, "ple_norm_key.weight",
                     "ple.norm_key.weight", hc, 1, f32, N::kNormPlusOne});
    visit(LayerField{&L::ple_norm_query, &D::ple_norm_query,
                     "ple_norm_query.weight", "ple.norm_query.weight", hc, 1,
                     f32, N::kNormPlusOne});
    visit(LayerField{&L::ple_norm_conv, &D::ple_norm_conv,
                     "ple_norm_conv.weight", "ple.norm_conv.weight", hc, 1, f32,
                     N::kNormPlusOne});
    visit(LayerField{&L::ple_conv1d, &D::ple_conv1d, "ple_conv1d.weight",
                     "ple.conv1d.weight", c.ple_conv_kernel, hc, f32,
                     N::kWiden});
  }
  visit(LayerField{&L::router, nullptr, "ffn_gate_inp.weight",
                   "mlp.gate.weight", hidden, c.num_experts, f32, N::kPlain});
  visit(LayerField{&L::shexp_gate_inp, nullptr, "ffn_gate_inp_shexp.weight",
                   "mlp.shared_expert_gate.weight", hidden, 1, f32, N::kPlain});
  visit(LayerField{&L::ffn_gate_exps, &D::ffn_gate_exps, "ffn_gate_exps.weight",
                   "mlp.experts.{}.gate_proj", hidden, c.expert_ff, bank,
                   N::kProjection, c.num_experts});
  visit(LayerField{&L::ffn_up_exps, &D::ffn_up_exps, "ffn_up_exps.weight",
                   "mlp.experts.{}.up_proj", hidden, c.expert_ff, bank,
                   N::kProjection, c.num_experts});
  visit(LayerField{&L::ffn_down_exps, &D::ffn_down_exps, "ffn_down_exps.weight",
                   "mlp.experts.{}.down_proj", c.expert_ff, hidden, bank,
                   N::kProjection, c.num_experts});
  visit(LayerField{&L::shexp_gate, &D::shexp_gate, "ffn_gate_shexp.weight",
                   "mlp.shared_expert.gate_proj", hidden, c.shared_expert_ff,
                   dense, N::kProjection});
  visit(LayerField{&L::shexp_up, &D::shexp_up, "ffn_up_shexp.weight",
                   "mlp.shared_expert.up_proj", hidden, c.shared_expert_ff,
                   dense, N::kProjection});
  visit(LayerField{&L::shexp_down, &D::shexp_down, "ffn_down_shexp.weight",
                   "mlp.shared_expert.down_proj", c.shared_expert_ff, hidden,
                   dense, N::kProjection});
  if (nextn) {
    visit(LayerField{&L::nextn_enorm, &D::nextn_enorm, "nextn.enorm.weight",
                     "mtp.pre_fc_norm_embedding.weight", hidden, 1, f32,
                     N::kNormPlusOne});
    visit(LayerField{&L::nextn_hnorm, &D::nextn_hnorm, "nextn.hnorm.weight",
                     "mtp.pre_fc_norm_hidden.weight", hc, 1, f32,
                     N::kNormPlusOne});
  }
}

}  // namespace gufo::models::qwen4exp
