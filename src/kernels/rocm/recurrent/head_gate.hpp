#pragma once
#include "src/kernels/rocm/recurrent/epilogue.hpp"
#include "src/kernels/rocm/recurrent/gates.hpp"

namespace gufo::hip::recurrent {
// One wave owns one value head; lane i holds channels i, i+32, ... .
template<unsigned Values>
__device__ __forceinline__ void GatedHeadValues(
    float (&values)[Values], const float* raw, const float* weight,
    const float* gate, unsigned width, unsigned lane, float eps,
    GateActivation activation) {
  float squared = 0.0F;
#pragma unroll
  for (unsigned j = 0; j < Values; ++j) {
    const auto c = 32 * j + lane;
    values[j] = c < width ? raw[c] : 0.0F;
    squared = fmaf(values[j], values[j], squared);
  }
#pragma unroll
  for (int mask = 16; mask; mask >>= 1)
    squared += __shfl_xor(squared, mask);
  const float inv = rsqrtf(squared / width + eps);
#pragma unroll
  for (unsigned j = 0; j < Values; ++j) {
    const auto c = 32 * j + lane;
    if (c < width) {
      float v = values[j] * inv * (weight ? weight[c] : 1.0F);
      if (gate) {
        const float g = gate[c], sigmoid = Beta(g);
        v *= activation == GateActivation::kSilu ? g * sigmoid : sigmoid;
      }
      values[j] = v;
    }
  }
}
}  // namespace gufo::hip::recurrent
