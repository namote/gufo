#pragma once
#include <hip/hip_bfloat16.h>

#include "src/kernels/rocm/attention/normalize_head.hpp"

namespace gufo::hip::attention {
// Normalize each head of a fused [tokens, Q+K+V, width] projection. Each
// rotary axis contains two contiguous half-vectors. V has no learned gain.
template<class Phase>
__global__ void NormalizedQkv(const float* input, const hip_bfloat16* qw,
                              const hip_bfloat16* kw, hip_bfloat16* q,
                              hip_bfloat16* k, hip_bfloat16* v, unsigned heads,
                              unsigned kv, unsigned width, unsigned axis_width,
                              float epsilon, Phase phase) {
  const size_t t = blockIdx.x, h = blockIdx.y;
  const auto* row = input + (t * (heads + 2 * kv) + h) * width;
  __shared__ float waves[8];
  const bool value = h >= heads + kv;
  auto* out = h < heads ? q + (t * heads + h) * width
              : value   ? v + (t * kv + h - heads - kv) * width
                        : k + (t * kv + h - heads) * width;
  const auto* weight = value ? nullptr : (h < heads ? qw : kw);
  NormalizeHead(
      width, value ? 0 : width / 2, epsilon, waves,
      [&](unsigned c) { return row[c]; },
      [&](unsigned c) { return weight ? float(weight[c]) : 1.F; },
      [&](unsigned pair) { return phase(t, pair); },
      [&](unsigned c, float x) { out[c] = hip_bfloat16(x); }, axis_width / 2);
}
}  // namespace gufo::hip::attention
