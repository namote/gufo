#pragma once
#include <hip/hip_runtime.h>

#include <cmath>

#include "src/kernels/rocm/sampling/softcap.hpp"

namespace gufo::hip::linear_sampling {
// Independent rows may supply device-side parameters (graph replay) or a
// scalar draw. Each row owns 2 * blocks + 1 scratch values.
template<class Real>
struct LinearRows {
  const float* logits;
  int vocab;
  const float* temp{};
  const float* min_p{};
  const Real* draw{};
  Real* workspace;
  int* out;
  float temperature{1}, minimum{}, cap{};
  Real uniform{};
  const int* map{};
  int* previous{};
  float* confidence{};
  bool greedy{};
  __device__ float Score(int row, int i) const {
    float x = logits[size_t(row) * vocab + i];
    if (!isfinite(x))
      return -INFINITY;
    return ::gufo::hip::logits::Softcap(x, cap);
  }
  __device__ Real Temperature(int row) const {
    return temp ? temp[row] : temperature;
  }
};

template<class Real>
struct LinearWeights {
  Real maximum, temperature, floor;
  __device__ LinearWeights(Real m, Real t, Real min_p,
                           Real minimum_temperature = 0)
      : maximum(m),
        temperature(fmax(t, minimum_temperature)),
        floor(min_p > 0 ? m + t * log(min_p) : -INFINITY) {}
  __device__ Real operator()(float x) const {
    return isfinite(x) && Real(x) >= floor
               ? exp((Real(x) - maximum) / temperature)
               : Real(0);
  }
};

// Return the first interval crossing target. A draw rounded up to total mass
// belongs to the last positive interval. An empty distribution returns -1.
template<class Real, class Mass>
__device__ int LocateMass(int lo, int hi, Real target, Real& prefix,
                          Mass mass) {
  int chosen = -1;
  Real start = prefix;
  for (int i = lo; i < hi; ++i) {
    const Real w = mass(i);
    if (w > 0) {
      chosen = i;
      prefix = start;
      start += w;
      if (target < start)
        break;
    }
  }
  return chosen;
}

template<bool Sum, class Real>
__global__ void LinearPart(LinearRows<Real> a, int blocks) {
  const int row = blockIdx.y, tile = blockIdx.x, lane = threadIdx.x;
  const Real t = a.Temperature(row);
  if (!(t > 0))
    return;
  const int step = (a.vocab + blocks - 1) / blocks, lo = tile * step,
            hi = min(a.vocab, lo + step);
  Real* ws = a.workspace + size_t(row) * (2 * blocks + 1);
  __shared__ Real maximum;
  if constexpr (Sum) {
    if (lane == 0) {
      Real m = -INFINITY;
      for (int i = 0; i < blocks; ++i)
        m = fmax(m, ws[i]);
      maximum = m;
      if (!tile)
        ws[2 * blocks] = m;
    }
    __syncthreads();
  }
  Real v = Sum ? 0 : -INFINITY;
  if constexpr (Sum) {
    const LinearWeights<Real> weight(maximum, t,
                                     a.min_p ? a.min_p[row] : a.minimum);
    for (int i = lo + lane; i < hi; i += 256)
      v += weight(a.Score(row, i));
  } else {
    for (int i = lo + lane; i < hi; i += 256)
      v = fmax(v, Real(a.Score(row, i)));
  }
  __shared__ Real red[8];
  for (int d = 16; d; d /= 2) {
    const Real other = __shfl_xor(v, d, 32);
    v = Sum ? v + other : fmax(v, other);
  }
  if (lane % 32 == 0)
    red[lane / 32] = v;
  __syncthreads();
  if (lane == 0) {
    Real result = Sum ? 0 : -INFINITY;
    for (int i = 0; i < 8; ++i)
      result = Sum ? result + red[i] : fmax(result, red[i]);
    ws[(Sum ? blocks : 0) + tile] = result;
  }
}

template<class Real>
__global__ void LinearPick(LinearRows<Real> a, int blocks) {
  const int row = blockIdx.x, lane = threadIdx.x;
  const Real t = a.Temperature(row);
  if (!(t > 0))
    return;
  const Real* ws = a.workspace + size_t(row) * (2 * blocks + 1);
  const Real maximum = ws[2 * blocks];
  const LinearWeights<Real> weight(maximum, t,
                                   a.min_p ? a.min_p[row] : a.minimum);
  __shared__ int tile;
  __shared__ Real total, target, start, slices[256];
  if (lane == 0) {
    Real sum = 0;
    for (int b = 0; b < blocks; ++b)
      sum += ws[blocks + b];
    total = sum;
    target = (a.draw ? a.draw[row] : a.uniform) * sum;
    Real prefix = 0;
    if (a.greedy) {
      tile = -1;
      for (int b = 0; b < blocks && isfinite(maximum); ++b)
        if (ws[b] == maximum) {
          tile = b;
          break;
        }
    } else {
      tile = LocateMass(0, blocks, target, prefix,
                        [&](int b) { return ws[blocks + b]; });
    }
    start = prefix;
  }
  __syncthreads();
  const int step = (a.vocab + blocks - 1) / blocks, lo = max(tile, 0) * step,
            hi = min(a.vocab, lo + step);
  const int span = (hi - lo + 255) / 256, first = lo + lane * span;
  auto mass = [&](int i) {
    return a.greedy ? Real(a.Score(row, i) == maximum)
                    : weight(a.Score(row, i));
  };
  Real sum = 0;
  if (tile >= 0)
    for (int i = first; i < min(hi, first + span); ++i)
      sum += mass(i);
  slices[lane] = sum;
  __syncthreads();
  if (lane == 0) {
    Real prefix = start;
    const Real u = a.greedy ? 0 : target;
    const int slice =
        LocateMass(0, 256, u, prefix, [&](int i) { return slices[i]; });
    int index = -1;
    if (slice >= 0) {
      const int b = lo + slice * span;
      index = LocateMass(b, min(hi, b + span), u, prefix, mass);
    }
    const int token = index >= 0 && a.map ? a.map[index] : index;
    a.out[row] = token;
    if (a.previous && index >= 0)
      *a.previous = token;
    if (a.confidence)
      a.confidence[row] =
          index >= 0 ? float(weight(a.Score(row, index)) / total) : 0.f;
  }
}

template<class Real>
void SampleRows(LinearRows<Real> a, int rows, int blocks, hipStream_t s) {
  if (rows <= 0)
    return;
  const dim3 grid(blocks, rows);
  LinearPart<false><<<grid, 256, 0, s>>>(a, blocks);
  LinearPart<true><<<grid, 256, 0, s>>>(a, blocks);
  LinearPick<<<rows, 256, 0, s>>>(a, blocks);
}
}  // namespace gufo::hip::linear_sampling
