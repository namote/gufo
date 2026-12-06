#pragma once

#include "src/kernels/rocm/norm/rows.hpp"

namespace gufo::hip::residual {
struct MixOutput {
  float* values;
  _Float16* half;
  const float* weight;
  float* inverse;
};

// Attention over normalized residual streams. One block owns a single output
// row and optionally normalizes it for the following projection.
template<class Inputs>
__global__ void AttentionMix(Inputs args, unsigned states, unsigned width,
                             float eps) {
  const unsigned q = blockIdx.x, row = blockIdx.y;
  const auto* query = args.Query(q);
  args.Prepare(row, width);
  __syncthreads();
  extern __shared__ float shared[];
  float* scores = shared;
  float* inv = shared + states;
  float* mixed = inv + states;
  const unsigned lane = threadIdx.x % 32;
  for (unsigned s = threadIdx.x / 32; s < states; s += blockDim.x / 32) {
    const auto* x = args.State(row, s, width);
    float energy = 0, dot = 0;
    for (unsigned c = lane; c < width; c += 32) {
      const float val = x[c];
      energy = __fmaf_rn(val, val, energy);
      dot = __fmaf_rn(val, query[c], dot);
    }
    for (int d = 16; d; d /= 2) {
      energy += __shfl_xor(energy, d, 32);
      dot += __shfl_xor(dot, d, 32);
    }
    if (!lane) {
      inv[s] = norm::ScaleFromEnergy(energy, width, eps);
      scores[s] = dot * inv[s] * rsqrtf(float(width));
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float mx = -INFINITY, z = 0;
    for (unsigned s = 0; s < states; ++s)
      mx = fmaxf(mx, scores[s]);
    for (unsigned s = 0; s < states; ++s) {
      scores[s] = expf(scores[s] - mx);
      z += scores[s];
    }
    for (unsigned s = 0; s < states; ++s)
      scores[s] = (scores[s] / z) * inv[s];
  }
  __syncthreads();
  const auto output = args.Destination(row, q, width);
  const bool norm = output.weight || output.inverse;
  float ss = 0;
  for (unsigned c = threadIdx.x; c < width; c += blockDim.x) {
    float v = 0;
    for (unsigned s = 0; s < states; ++s)
      v = __fmaf_rn(scores[s], args.State(row, s, width)[c], v);
    if (norm) {
      ss = __fmaf_rn(v, v, ss);
      if (output.weight)
        mixed[c] = v;
      else {
        output.values[c] = v;
        if (output.half)
          output.half[c] = static_cast<_Float16>(v);
      }
    } else {
      output.values[c] = v;
      if (output.half)
        output.half[c] = static_cast<_Float16>(v);
    }
  }
  if (norm) {
    __shared__ float waves[8];
    const float scale = gufo::hip::norm::InverseRms(ss, width, eps, waves);
    if (output.inverse && threadIdx.x == 0)
      *output.inverse = scale;
    if (!output.weight)
      return;
    for (unsigned c = threadIdx.x; c < width; c += blockDim.x) {
      const float v = (mixed[c] * scale) * output.weight[c];
      output.values[c] = v;
      if (output.half)
        output.half[c] = static_cast<_Float16>(v);
    }
  }
}
}  // namespace gufo::hip::residual
