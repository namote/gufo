#pragma once
#include "src/core/quant/exl3/projection.hpp"
#include "src/families/decoder/operands.hpp"
#include "src/kernels/rocm/norm/projection_ops.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/hip/model_programs.hpp"
#include "src/models/qwen/hip/ops/attention.hpp"
#include "src/models/qwen/hip/ops/gemv.hpp"
#include "src/models/qwen/launch_plan.hpp"
namespace gufo::hip {

inline QwenExl3Groups BindExl3Groups(
    const models::QwenLayerWeights& w,
    const quant::exl3::ReferenceScratch* scratch) {
  const auto group =
      [&](std::initializer_list<const quant::exl3::DeviceLinear*> weights) {
        return CanGroupExl3(weights, scratch);
      };
  const auto g = w.ffn_gate.exl3, u = w.ffn_up.exl3, d = w.ffn_down.exl3;
  return {w.is_full_attention
              ? group({w.attn_q.exl3, w.attn_k.exl3, w.attn_v.exl3})
              : group({w.attn_qkv.exl3, w.attn_gate.exl3}),
          group({g, u}), CanFuseExl3Mlp(g, u, d, scratch)};
}

enum class Exl3Group { Attention, Recurrent, GateUp };
/// The plan selects the layer's group at load time. Single-token and batched
/// passes have the same operand ordering and differ only in their row count.
template<Exl3Group Group, class Scratch>
inline void LaunchExl3Group(const models::QwenLayerWeights& layer,
                            const Scratch& s, unsigned rows,
                            const quant::exl3::ReferenceScratch* exl,
                            hipStream_t stream, QwenExl3Groups routes,
                            bool rotated = false) {
  const auto run = [&](std::initializer_list<Exl3FastTarget> group) {
    LaunchExl3Projections(
        std::span(group.begin(), group.size()), s.decode.normed.data(), rows,
        exl, stream,
        Group == Exl3Group::GateUp ? routes.gate_up : routes.attention, 0,
        rotated);
  };
  const auto target = [](const models::QwenTensorRef& w, float* out) {
    return Exl3FastTarget{w.exl3, out, w.exl3 ? w.exl3->n : 0};
  };
  if constexpr (Group == Exl3Group::Attention)
    run({target(layer.attn_q, s.ssm.qkv.data()),
         target(layer.attn_k, s.attention.k.data()),
         target(layer.attn_v, s.attention.v.data())});
  else if constexpr (Group == Exl3Group::Recurrent)
    run({target(layer.attn_qkv, s.ssm.qkv.data()),
         target(layer.attn_gate, s.ssm.gate.data())});
  else
    run({target(layer.ffn_gate, s.ffn.gate.data()),
         target(layer.ffn_up, s.ffn.up.data())});
}

/// The largest input width of the model's projections (workspace sizing).
[[nodiscard]] inline std::size_t MaxExl3InputWidth(
    const models::qwen::ModelConfig& config) noexcept {
  std::size_t width = config.hidden_size;
  width = std::max<std::size_t>(width, config.intermediate_size);
  width = std::max<std::size_t>(width, config.ssm_inner_size);
  width = std::max<std::size_t>(width, config.AttentionSize());
  return width;
}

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
    const models::qwen::ModelConfig& c,
    const families::decoder::binding::RowBuffers& rows) {
  using namespace families::decoder::binding;
  return {rows[Qkv],
          rows[K],
          rows[V],
          rows[Gate],
          rows[Alpha],
          rows[Beta],
          rows[FfnGate],
          rows[Up],
          c.AttentionSize(),
          c.num_key_value_heads * c.head_dim,
          c.SsmQkvSize(),
          c.ssm_inner_size,
          c.ssm_time_step_rank,
          c.intermediate_size};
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
