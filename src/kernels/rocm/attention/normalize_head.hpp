#pragma once
#include "src/kernels/rocm/attention/rotary_phase.hpp"
#include "src/kernels/rocm/norm/rms.hpp"

namespace gufo::hip::attention {
struct IdentityRound {
  __device__ float operator()(float x) const { return x; }
};

// Each writer owns both rotary partners, so normalized output may alias input.
template<class Read, class Gamma, class Angle, class Store,
         class Round = IdentityRound>
__device__ void NormalizeHead(unsigned width, unsigned pairs, float epsilon,
                              float* waves, Read read, Gamma gamma, Angle angle,
                              Store store, unsigned axis_half = 0,
                              Round round = {}) {
  float energy = 0;
  for (unsigned c = threadIdx.x; c < width; c += blockDim.x) {
    const float x = read(c);
    energy = fmaf(x, x, energy);
  }
  const float inverse = norm::InverseRms(energy, width, epsilon, waves);
  auto value = [&](unsigned c) {
    return round(round(read(c) * inverse) * gamma(c));
  };
  const auto half = axis_half ? axis_half : pairs;
  for (unsigned c = threadIdx.x; c < pairs; c += blockDim.x) {
    const unsigned lo = axis_half ? (c / half) * 2 * half + c % half : c;
    const auto pair = angle(c).Rotate(value(lo), value(lo + half));
    store(lo, pair.x);
    store(lo + half, pair.y);
  }
  for (unsigned c = 2 * pairs + threadIdx.x; c < width; c += blockDim.x)
    store(c, value(c));
}

template<class T>
struct QkvHeads {
  const T *packed, *bias, *q_gamma, *k_gamma, *cosine, *sine;
  T *query, *key, *value;
  unsigned rows, heads, width, half;
  float epsilon;
  bool head_major;
};

template<class T>
__global__ void NormalizeQkvHeadsKernel(QkvHeads<T> a) {
  const unsigned row = blockIdx.y, head = blockIdx.x / 2, kind = blockIdx.x % 2;
  const auto base = (size_t(row) * a.heads + head) * 3 * a.width;
  const auto dst = (a.head_major ? size_t(head) * a.rows + row
                                 : size_t(row) * a.heads + head) *
                   a.width;
  T* out = (kind ? a.key : a.query) + dst;
  const T* weight = kind ? a.k_gamma : a.q_gamma;
  const auto read = [&](unsigned c) {
    if (!a.packed)
      return float(out[c]);
    const size_t offset = size_t(kind) * a.width + c;
    return float(a.packed[base + offset]) +
           (a.bias ? float(a.bias[size_t(head) * 3 * a.width + offset]) : 0.F);
  };
  const auto gamma = [&](unsigned c) {
    return weight ? float(weight[c]) : 1.F;
  };
  const auto angle = [&](unsigned c) {
    const auto i = size_t(row) * a.half + c;
    return RotaryPhase{float(a.sine[i]), float(a.cosine[i])};
  };
  __shared__ float waves[8];
  NormalizeHead(a.width, a.half, a.epsilon, waves, read, gamma, angle,
                [&](unsigned c, float x) { out[c] = T(x); });
  if (!kind && a.packed && a.value)
    for (unsigned c = threadIdx.x; c < a.width; c += blockDim.x) {
      const size_t offset = 2 * a.width + c;
      a.value[dst + c] = T(
          float(a.packed[base + offset]) +
          (a.bias ? float(a.bias[size_t(head) * 3 * a.width + offset]) : 0.F));
    }
}
template<class T>
void NormalizeQkvHeads(QkvHeads<T> a, hipStream_t stream) {
  if (a.rows && a.heads && a.width)
    NormalizeQkvHeadsKernel<<<dim3(2 * a.heads, a.rows), 256, 0, stream>>>(a);
}
}  // namespace gufo::hip::attention
