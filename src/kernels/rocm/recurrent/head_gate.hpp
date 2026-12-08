#pragma once
#include "src/kernels/rocm/recurrent/epilogue.hpp"
#include "src/kernels/rocm/recurrent/gates.hpp"
#include "src/kernels/rocm/w8a8/tiled_q8.hpp"

namespace gufo::hip::recurrent {
// One wave owns one value head; lane i holds channels i, i+32, ... .
template<bool Preloaded = false, unsigned Values>
__device__ __forceinline__ void GatedHeadValues(
    float (&values)[Values], const float* raw, const float* weight,
    const float* gate, unsigned width, unsigned lane, float eps,
    GateActivation activation, bool use_gate = true) {
  float squared = 0.0F;
#pragma unroll
  for (unsigned j = 0; j < Values; ++j) {
    const auto c = 32 * j + lane;
    values[j] = c < width ? raw[c] : 0.0F;
    squared = fmaf(values[j], values[j], squared);
  }
  const float inv = rsqrtf(WaveSum(squared) / width + eps);
#pragma unroll
  for (unsigned j = 0; j < Values; ++j) {
    const auto c = 32 * j + lane;
    if (c < width) {
#pragma clang fp contract(off) reassociate(off)
      const auto i = Preloaded ? j : c;
      float v = values[j] * inv * (weight ? weight[i] : 1.0F);
      if (gate && use_gate) {
        const float g = gate[i], sigmoid = Beta(g);
        v *= activation == GateActivation::kSilu ? g * sigmoid : sigmoid;
      }
      values[j] = v;
    }
  }
}
}  // namespace gufo::hip::recurrent
