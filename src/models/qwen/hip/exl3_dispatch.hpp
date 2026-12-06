#ifndef GUFO_MODELS_QWEN_HIP_EXL3_DISPATCH_HPP_
#define GUFO_MODELS_QWEN_HIP_EXL3_DISPATCH_HPP_

// Bind attention and feed-forward operands to shared EXL3 operators.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <stdexcept>

#include "src/models/qwen/state.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include "src/core/quant/exl3/projection.hpp"
#include "src/models/qwen/hip/model_programs.hpp"
#include "src/models/qwen/hip/ops/swiglu.hpp"

namespace gufo::hip {

/// Whether `weight` is an EXL3 projection.
[[nodiscard]] inline bool IsExl3(const models::QwenTensorRef& weight) noexcept {
  return weight.exl3 != nullptr;
}

// Resident descriptors and session capacity decide which matrices may share a
// launch.
inline QwenExl3Groups BindExl3Groups(
    const models::QwenLayerWeights& w,
    const quant::exl3::ReferenceScratch* scratch) {
  if (!scratch)
    return {};
  const auto ws = scratch->FastWorkspace();
  const auto group =
      [&](std::initializer_list<const quant::exl3::DeviceLinear*> weights) {
        std::array<Exl3FastTarget, kExl3FastMaxGroup> targets{};
        std::size_t at = 0;
        for (auto* descriptor : weights) {
          if (!descriptor)
            return false;
          targets[at++] = {descriptor, nullptr, descriptor->n};
        }
        return Exl3FastGroupSupported(std::span(targets).first(at), ws);
      };
  const auto g = w.ffn_gate.exl3, u = w.ffn_up.exl3, d = w.ffn_down.exl3;
  return {
      w.is_full_attention ? group({w.attn_q.exl3, w.attn_k.exl3, w.attn_v.exl3})
                          : group({w.attn_qkv.exl3, w.attn_gate.exl3}),
      group({g, u}),
      g && u && d &&
          Exl3FastMlpSupported({g, u, d, nullptr, nullptr, nullptr, d->n}, ws)};
}

/// The FFN of `rows` rows: out = down(silu(x gate) * (x up)). Decode and
/// verify rows run the fused MLP (two GEMV launches per 8 rows, no FP32
/// activation); otherwise gate/up, SwiGLU into `activation`, then down.
/// gate_y, up_y and activation are rows x intermediate FP32 scratch; out has
/// rows of hidden floats.
inline void LaunchExl3SwiGLUMlp(const models::QwenTensorRef& gate,
                                const models::QwenTensorRef& up,
                                const models::QwenTensorRef& down,
                                const float* x, std::size_t rows, float* gate_y,
                                float* up_y, float* activation, float* out,
                                const quant::exl3::ReferenceScratch* scratch,
                                hipStream_t stream, QwenExl3Groups groups,
                                bool input_rotated = false) {
  if (scratch == nullptr || gate.exl3 == nullptr || up.exl3 == nullptr ||
      down.exl3 == nullptr) {
    throw std::logic_error("EXL3 MLP without descriptors or workspace");
  }
  if (groups.mlp && rows <= kExl3FastMaxRows) {
    const auto workspace = scratch->FastWorkspace();
    const Exl3FastMlp mlp{gate.exl3, up.exl3, down.exl3,   gate_y,
                          up_y,      out,     down.exl3->n};

    LaunchExl3FastMlp(mlp, x, gate.exl3->k, rows, workspace, stream,
                      input_rotated && rows == 1);
    return;
  }
  const Exl3FastTarget gate_up[] = {{gate.exl3, gate_y, gate.exl3->n},
                                    {up.exl3, up_y, up.exl3->n}};
  LaunchExl3Projections(gate_up, x, rows, scratch, stream, groups.gate_up);
  LaunchBatchedSwiGLUActivation(gate_y, up_y, activation, nullptr,
                                rows * gate.exl3->n, stream);
  LaunchExl3Projection(down.exl3, activation, rows, out, scratch, stream);
}

// The norm writes one rotation slab per consumer. The following projection
// group uses these descriptors in the same order.
struct Exl3NormGroup {
  std::array<const quant::exl3::DeviceLinear*, kExl3FastMaxGroup> inputs{};
  std::size_t count{};
  static Exl3NormGroup Bind(
      const quant::exl3::ReferenceScratch* scratch, unsigned width,
      std::initializer_list<const models::QwenTensorRef*> weights) {
    Exl3NormGroup group;
    if (!scratch || !scratch->fast_input || !weights.size() ||
        weights.size() > group.inputs.size() ||
        width > scratch->fast_input_elements / weights.size() /
                    kExl3FastRotatedRows)
      return {};
    for (auto* w : weights) {
      if (!w->exl3 || w->exl3->k != width || !Exl3FastSupported(*w->exl3))
        return {};
      group.inputs[group.count++] = w->exl3;
    }
    return group;
  }
};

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

}  // namespace gufo::hip

#endif  // defined(ENGINE_ENABLE_HIP)
#endif  // GUFO_MODELS_QWEN_HIP_EXL3_DISPATCH_HPP_
