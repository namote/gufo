#pragma once

#include <stdexcept>

#include "src/models/qwen4exp/kernels/rocm/exl3_moe.hpp"
#include "src/models/qwen4exp/kernels/rocm/kernels.hpp"

namespace gufo::models::qwen4exp::rocm {

inline void Exl3Projection(const DeviceTensor& w, const float* x, float* out,
                           std::uint32_t rows, const Exl3Scratch& scratch,
                           hipStream_t stream, bool fast = true,
                           const std::uint16_t* rotated = nullptr) {
  if (w.exl3 == nullptr) {
    WeightType type;
    switch (w.type) {
      case core::GgmlType::kF32:
        type = WeightType::kF32;
        break;
      case core::GgmlType::kF16:
        type = WeightType::kF16;
        break;
      case core::GgmlType::kBF16:
        type = WeightType::kBF16;
        break;
      default:
        throw std::invalid_argument("unsupported EXL3 plain operand");
    }
    SmallGemmStable(w.data, type, x, out, rows, w.rows, w.cols, stream);
    if (auto status = hipGetLastError(); status != hipSuccess)
      throw std::runtime_error(hipGetErrorString(status));
    return;
  }
  const auto kernels = ResolveExl3Decode(w, scratch, fast);
  const auto launch =
      kernels[rotated && rows <= gufo::hip::kExl3FastRotatedRows];
  launch(w, x, out, rows, scratch, stream, rotated, nullptr, nullptr);
}

inline void Exl3ProjectionSlices(const DeviceTensor& a, float* out_a,
                                 const DeviceTensor& b, float* out_b,
                                 const float* x, std::uint32_t rows,
                                 const Exl3Scratch& scratch, hipStream_t stream,
                                 bool fast = true) {
  if (a.exl3 == nullptr || a.exl3 != b.exl3 ||
      (a.output_begin == 0 && a.rows == a.exl3->n) ||
      (b.output_begin == 0 && b.rows == b.exl3->n))
    throw std::logic_error("EXL3 slice pair requires two views of one tensor");
  ResolveExl3Decode(a, scratch, fast)[0](a, x, out_a, rows, scratch, stream,
                                         nullptr, &b, out_b);
}

inline bool Exl3SharedMlp(const DeviceLayer& l, const float* x, float* gate,
                          float* up, float* out, std::uint32_t rows,
                          const Exl3Scratch& scratch, hipStream_t stream,
                          const std::uint16_t* rotated = nullptr) {
  if (rows == 0)
    return false;
  const auto ws = scratch.projection.FastWorkspace();
  const gufo::hip::Exl3FastMlp mlp{
      l.shexp_gate.exl3, l.shexp_up.exl3, l.shexp_down.exl3, gate, up, out,
      l.shexp_down.rows};
  if (!gufo::hip::Exl3FastMlpSupported(mlp, ws))
    return false;
  const gufo::hip::Exl3FastWorkspace pre{const_cast<std::uint16_t*>(rotated),
                                         scratch.rotated_input_elements,
                                         ws.counters,
                                         ws.counter_count,
                                         ws.down_input,
                                         ws.down_input_elements};
  if (rotated != nullptr && rows <= gufo::hip::kExl3FastRotatedRows &&
      gufo::hip::Exl3FastMlpSupported(mlp, pre)) {
    gufo::hip::LaunchExl3FastMlp(mlp, x, l.shexp_gate.cols, rows, pre, stream,
                                 true);
    return true;
  }
  gufo::hip::LaunchExl3FastMlp(mlp, x, l.shexp_gate.cols, rows, ws, stream);
  return true;
}

}  // namespace gufo::models::qwen4exp::rocm
