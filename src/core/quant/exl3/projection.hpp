#pragma once
#include <algorithm>
#include <array>
#include <initializer_list>
#include <stdexcept>

#include "src/core/quant/exl3/prefill_gemm.hpp"
#include "src/core/quant/exl3/reference.hpp"
#include "src/core/weights/tensor_ref.hpp"
#include "src/kernels/rocm/activation/swiglu.hpp"

namespace gufo::hip {
/// y[r][0..n) = x[r][0..k) W for `rows` rows of an EXL3 projection; strides
/// in floats (0 means dense: k and n). `scratch` is the session's workspace
/// selected at load time.
inline void LaunchExl3Projection(const quant::exl3::DeviceLinear* descriptor,
                                 const float* x, std::size_t rows, float* y,
                                 const quant::exl3::ReferenceScratch* scratch,
                                 hipStream_t stream, std::size_t x_stride = 0,
                                 std::size_t y_stride = 0,
                                 Exl3Pass pass = Exl3Pass::kDecodeVerify) {
  if (descriptor == nullptr || scratch == nullptr) {
    throw std::logic_error(
        "EXL3 projection without a descriptor or session workspace");
  }
  if (!rows)
    return;
  const auto& linear = *descriptor;
  if (pass == Exl3Pass::kPrefillGemm) {
    if (!linear.k || !scratch->fast_prefill_input ||
        rows > scratch->fast_prefill_input_elements / linear.k ||
        (y_stride && y_stride != linear.n))
      throw std::invalid_argument(
          "EXL3 prefill operand does not fit its bound workspace");
    LaunchExl3RotateRows(x, x_stride != 0 ? x_stride : linear.k, rows, linear.k,
                         linear.suh, scratch->fast_prefill_input, stream);
    LaunchExl3PrefillGemm(linear, scratch->fast_prefill_input, y, rows, false,
                          stream, scratch->HalfWeights());
    return;
  }
  x_stride = x_stride ? x_stride : linear.k;
  y_stride = y_stride ? y_stride : linear.n;
  if (scratch->fast_input) {
    LaunchExl3FastProjection(linear, x, x_stride, rows, y, y_stride,
                             scratch->FastWorkspace(), stream);
    return;
  }
  if (!linear.k || scratch->rotated_elements < linear.k)
    throw std::invalid_argument(
        "EXL3 reference workspace cannot hold one input row");
  const auto tile = scratch->rotated_elements / linear.k;
  for (std::size_t first = 0; first < rows; first += tile) {
    quant::exl3::LaunchReferenceProjection(
        linear, x + first * x_stride, x_stride, std::min(tile, rows - first),
        y + first * y_stride, y_stride, *scratch, stream);
  }
}

/// One projection of a shared-input group (q/k/v, qkv/z, gate/up): its
/// weight, output rows and output stride in floats (0: dense, n).
/// Every output's projection of the same input rows. Decode and verify rows
/// of a group the fast path takes run as one launch per pass of 8 rows; any
/// other group runs projection by projection through LaunchExl3Projection.
/// `input_rotated`: the input norm wrote this group's rotated
/// input (rows == 1); x still holds the unrotated rows for any fallback.
inline void LaunchExl3Projections(std::span<const Exl3FastTarget> outputs,
                                  const float* x, std::size_t rows,
                                  const quant::exl3::ReferenceScratch* scratch,
                                  hipStream_t stream, bool grouped,
                                  std::size_t x_stride = 0,
                                  bool input_rotated = false) {
  if (scratch == nullptr || outputs.empty()) {
    throw std::logic_error(
        "EXL3 projection group without outputs or workspace");
  }
  if (grouped && rows <= kExl3FastMaxRows) {
    LaunchExl3FastProjections(
        outputs, x, x_stride ? x_stride : outputs.front().linear->k, rows,
        scratch->FastWorkspace(), stream, input_rotated && rows == 1);
    return;
  }
  for (const auto& output : outputs) {
    LaunchExl3Projection(output.linear, x, rows, output.y, scratch, stream,
                         x_stride, output.y_stride);
  }
}

inline bool CanGroupExl3(
    std::initializer_list<const quant::exl3::DeviceLinear*> weights,
    const quant::exl3::ReferenceScratch* scratch) {
  if (!scratch || weights.size() > kExl3FastMaxGroup)
    return false;
  const auto ws = scratch->FastWorkspace();
  std::array<Exl3FastTarget, kExl3FastMaxGroup> targets{};
  std::size_t at = 0;
  for (auto* descriptor : weights) {
    if (!descriptor)
      return false;
    targets[at++] = {descriptor, nullptr, descriptor->n};
  }
  return Exl3FastGroupSupported(std::span(targets).first(at), ws);
}
inline bool CanFuseExl3Mlp(const quant::exl3::DeviceLinear* gate,
                           const quant::exl3::DeviceLinear* up,
                           const quant::exl3::DeviceLinear* down,
                           const quant::exl3::ReferenceScratch* scratch) {
  return scratch && gate && up && down &&
         Exl3FastMlpSupported(
             {gate, up, down, nullptr, nullptr, nullptr, down->n},
             scratch->FastWorkspace());
}

/// The FFN of `rows` rows: out = down(silu(x gate) * (x up)). Decode and
/// verify rows run the fused MLP (two GEMV launches per 8 rows, no FP32
/// activation); otherwise gate/up, SwiGLU into `activation`, then down.
/// gate_y, up_y and activation are rows x intermediate FP32 scratch; out has
/// rows of hidden floats.
inline void LaunchExl3SwiGLUMlp(const core::weights::TensorRef& gate,
                                const core::weights::TensorRef& up,
                                const core::weights::TensorRef& down,
                                const float* x, std::size_t rows, float* gate_y,
                                float* up_y, float* activation, float* out,
                                const quant::exl3::ReferenceScratch* scratch,
                                hipStream_t stream, bool grouped, bool fused,
                                bool input_rotated = false) {
  if (scratch == nullptr || gate.exl3 == nullptr || up.exl3 == nullptr ||
      down.exl3 == nullptr) {
    throw std::logic_error("EXL3 MLP without descriptors or workspace");
  }
  if (fused && rows <= kExl3FastMaxRows) {
    const auto workspace = scratch->FastWorkspace();
    const Exl3FastMlp mlp{gate.exl3, up.exl3, down.exl3,   gate_y,
                          up_y,      out,     down.exl3->n};

    LaunchExl3FastMlp(mlp, x, gate.exl3->k, rows, workspace, stream,
                      input_rotated && rows == 1);
    return;
  }
  const Exl3FastTarget gate_up[] = {{gate.exl3, gate_y, gate.exl3->n},
                                    {up.exl3, up_y, up.exl3->n}};
  LaunchExl3Projections(gate_up, x, rows, scratch, stream, grouped);
  const auto elements = rows * gate.exl3->n;
  activation::SwiGlu(gate_y, up_y, activation, nullptr, 1, elements, elements,
                     stream);
  LaunchExl3Projection(down.exl3, activation, rows, out, scratch, stream);
}

// The norm writes one rotation slab per consumer. The following projection
// group uses these descriptors in the same order.
struct Exl3NormGroup {
  std::array<const quant::exl3::DeviceLinear*, kExl3FastMaxGroup> inputs{};
  std::size_t count{};
  static Exl3NormGroup Bind(
      const quant::exl3::ReferenceScratch* scratch, unsigned width,
      std::initializer_list<const core::weights::TensorRef*> weights) {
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

}  // namespace gufo::hip
