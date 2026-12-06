#pragma once

#include <algorithm>

#include "src/kernels/rocm/attention/rotary_phase.hpp"

namespace gufo::hip::attention {

template<bool Yarn>
__global__ void RotateHeadsKernel(float* q, float* k, unsigned q_heads,
                                  unsigned k_heads, unsigned width,
                                  unsigned rotary, unsigned scalar_pos,
                                  const unsigned* position, float theta,
                                  const DeviceRope* rope, YarnRope yarn,
                                  std::size_t pairs) {
  const auto idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= pairs)
    return;
  const unsigned half = rotary / 2;
  const auto head_row = idx / half;
  const unsigned head = head_row % max(q_heads, k_heads);
  const auto row = head_row / max(q_heads, k_heads);
  const unsigned i = idx % half;
  const auto phase =
      HeadPhase(theta, rotary, i, (position ? *position : scalar_pos) + row,
                rope, Yarn ? &yarn : nullptr);
  const auto rotate = [&](float* x, unsigned heads) {
    if (x && head < heads) {
      auto* v = x + (row * heads + head) * width + i;
      const auto pair = phase.Rotate(v[0], v[half]);
      v[0] = pair.x;
      v[half] = pair.y;
    }
  };
  rotate(q, q_heads);
  rotate(k, k_heads);
}

inline void RotateHeads(float* q, float* k, std::size_t rows, unsigned q_heads,
                        unsigned k_heads, unsigned width, unsigned rotary,
                        unsigned scalar_pos, const unsigned* position,
                        float theta, hipStream_t stream, const DeviceRope* rope,
                        const YarnRope& yarn = {}) {
  const auto pairs = rows * std::max(q_heads, k_heads) * (rotary / 2);
  if (!pairs)
    return;
  const auto launch = [&]<bool Yarn>() {
    RotateHeadsKernel<Yarn><<<(pairs + 255) / 256, 256, 0, stream>>>(
        q, k, q_heads, k_heads, width, rotary, scalar_pos, position, theta,
        rope, yarn, pairs);
  };
  if (yarn.enabled)
    launch.template operator()<true>();
  else
    launch.template operator()<false>();
}
}  // namespace gufo::hip::attention
