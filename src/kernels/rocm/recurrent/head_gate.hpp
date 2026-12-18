#pragma once
#include "src/kernels/rocm/recurrent/epilogue.hpp"
#include "src/kernels/rocm/recurrent/gates.hpp"
#include "src/kernels/rocm/w8a8/tiled_q8.hpp"

namespace gufo::hip::recurrent {
// One wave owns one value head; lane i holds channels i, i+32, ... . The
// gate multiplies the normalized row (kNormFirst) or the raw row before its
// RMS (kGateFirst).
template<bool Preloaded = false, unsigned Values>
__device__ __forceinline__ void GatedHeadValues(
    float (&values)[Values], const float* raw, const float* weight,
    const float* gate, unsigned width, unsigned lane, float eps,
    GateActivation activation, bool use_gate = true,
    GateOrder order = GateOrder::kNormFirst) {
  const bool gated = gate && use_gate;
  const auto gain = [&](unsigned j, unsigned c) {
#pragma clang fp contract(off) reassociate(off)
    const float g = gate[Preloaded ? j : c], sigmoid = activation::SigmoidF(g);
    return activation == GateActivation::kSilu ? g * sigmoid : sigmoid;
  };
  const bool gate_first = gated && order == GateOrder::kGateFirst;
  float squared = 0.0F;
#pragma unroll
  for (unsigned j = 0; j < Values; ++j) {
    const auto c = 32 * j + lane;
    values[j] = c < width ? raw[c] : 0.0F;
    if (gate_first && c < width) {
#pragma clang fp contract(off) reassociate(off)
      values[j] *= gain(j, c);
    }
    squared = fmaf(values[j], values[j], squared);
  }
  // epilogue.hip compiles strict and gdn.hip / delta_rows.hip fast: an
  // explicit FMA and the hardware reciprocal, reciprocal square root and
  // sigmoid round alike in every instance. A constant width folds rcpf, which
  // matches the runtime reciprocal only for powers of two (d = 128 today).
#if defined(__HIP_DEVICE_COMPILE__)
  const float inv = __builtin_amdgcn_rsqf(fmaf(
      WaveSum(squared), __builtin_amdgcn_rcpf(static_cast<float>(width)), eps));
#else
  const float inv = rsqrtf(WaveSum(squared) / width + eps);
#endif
#pragma unroll
  for (unsigned j = 0; j < Values; ++j) {
    const auto c = 32 * j + lane;
    if (c < width) {
#pragma clang fp contract(off) reassociate(off)
      const auto i = Preloaded ? j : c;
      float v = values[j] * inv * (weight ? weight[i] : 1.0F);
      if (gated && !gate_first)
        v *= gain(j, c);
      values[j] = v;
    }
  }
}
}  // namespace gufo::hip::recurrent
