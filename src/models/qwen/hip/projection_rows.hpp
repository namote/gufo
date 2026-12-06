#pragma once
#include "src/families/decoder/operands.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/hip/exl3_dispatch.hpp"
#include "src/models/qwen/hip/ops/attention.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"
#include "src/models/qwen/hip/ops/norm_residual.hpp"
#include "src/models/qwen/launch_plan.hpp"
namespace gufo::hip {
inline families::decoder::QkOperands QkPorts(
    float* q, float* k, const models::QwenLayerWeights& w,
    const models::qwen::ModelConfig& c) {
  return {
      {q, static_cast<const float*>(w.attn_q_norm.data), c.num_attention_heads},
      {k, static_cast<const float*>(w.attn_k_norm.data),
       c.num_key_value_heads}};
}
template<bool Batched>
void NormalizeHead(families::decoder::HeadOperands p, unsigned rows,
                   unsigned dim, hipStream_t stream) {
  if constexpr (Batched)
    LaunchBatchedPerHeadRMSNorm(p.values, p.scale, p.values, rows, p.heads, dim,
                                1e-6F, stream);
  else
    LaunchPerHeadRMSNorm(p.values, p.scale, p.values, p.heads, dim, 1e-6F,
                         stream);
}

struct QwenAttentionRows : families::decoder::AttentionOperands {
  QwenGpuArena& state;
  unsigned layer;
  float* kc = state.d_kv_cache;
  float* vc = OffsetIfPresent(kc, state.GetAttentionKvPlaneElements());
  void* kh = state.d_attention_kv_f16;
  void* vh = OffsetIfPresent(static_cast<std::uint16_t*>(kh),
                             state.GetAttentionKvPlaneElements());
  template<class... Position>
  void Store(const models::QwenLayerWeights& w,
             const models::qwen::ModelConfig& c, hipStream_t st,
             const models::qwen::vision::DeviceRope* rope,
             Position... position) const {
    const auto ports = QkPorts(q, k, w, c);
    const auto launch = [&](auto kernel) {
      kernel(q, k, v, ports.query.scale, ports.key.scale, q, k, kc, vc, kh, vh,
             state.GetKvBlockTable(), layer, position..., state.GetMaxContext(),
             ports.query.heads, ports.key.heads, c.head_dim, c.rotary_dim,
             c.rope_theta, 1e-6F, st, rope);
    };
    if constexpr (sizeof...(Position) == 1)
      launch(LaunchFusedQKNormRoPEKvWrite);
    else
      launch(LaunchBatchedFusedQKNormRoPEKvWrite);
  }
  template<class Position, class... Mode>
  void AttendRow(families::decoder::AttentionOperands r,
                 const models::qwen::ModelConfig& c, hipStream_t stream,
                 Position pos, Mode... mode) const {
    LaunchAttention(r.q, r.k, r.v, r.gate, kc, vc, kh, vh,
                    state.GetKvBlockTable(), r.out, layer, pos,
                    state.GetMaxContext(), c.num_attention_heads,
                    c.num_key_value_heads, c.head_dim, stream, mode...);
  }
};
inline families::decoder::MixerOperands BindMixerOperands(
    const models::qwen::ModelConfig& c, const QwenGpuScratchView& s) {
  return {s.ssm.qkv.data(),     s.attention.k.data(),
          s.attention.v.data(), s.ssm.gate.data(),
          s.ssm.alpha.data(),   s.ssm.beta.data(),
          s.ffn.gate.data(),    s.ffn.up.data(),
          c.AttentionSize(),    c.num_key_value_heads * c.head_dim,
          c.SsmQkvSize(),       c.ssm_inner_size,
          c.ssm_time_step_rank, c.intermediate_size};
}
struct QwenMatrixPorts {
  const models::QwenTensorRef& weight;
  float *input, *output;
};
inline QwenMatrixPorts BindMatrix(const models::QwenLayerWeights& w,
                                  QwenGpuArena& a,
                                  models::qwen::TextMatrix role,
                                  std::size_t context_offset = 0) {
  using namespace models::qwen;
  float* outputs[] = {a.d_ssm_qkv,  a.d_k,         a.d_v,        a.d_ssm_qkv,
                      a.d_ssm_gate, a.d_alpha_buf, a.d_beta_buf, a.d_attn_out,
                      a.d_attn_out, a.d_ffn_gate,  a.d_ffn_up,   a.d_ffn_out};
  float* x = role == Wo || role == Ws ? a.d_ssm_out + context_offset
             : role == Wd             ? a.d_ffn_act
                                      : a.d_normed;
  return {w.*text_matrices[role], x, outputs[role]};
}
// A bound matrix and dense FP32 rows. Decode, prompt, and verify supply
// different buffer views to the same projection families.
struct QwenProjectionRows {
  const models::QwenTensorRef& w;
  const float* x;
  float* y;
  unsigned rows, m, k;
  hipStream_t stream;
  const quant::exl3::ReferenceScratch* scratch;
  void Bf16() {
    LaunchExactBf16GEMMFp32SmallBatch(w.data, x, y, rows, m, k, stream);
  }
  void Quant() {
    LaunchBatchedQuantGEMMFp32(w.type, w.data, x, y, rows, m, k, stream);
  }
  void Gemv() {
    for (std::size_t i = 0; i < rows; ++i)
      LaunchGEMV(w.data, w.type, x + i * k, y + i * m, m, k, stream);
  }
  template<Exl3Pass pass>
  void Exl3() {
    LaunchExl3Projection(w.exl3, x, rows, y, scratch, stream, 0, 0, pass);
  }
};
}  // namespace gufo::hip
