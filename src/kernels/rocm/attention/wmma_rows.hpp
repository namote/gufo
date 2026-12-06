#pragma once

#include "src/kernels/rocm/attention/per_query.hpp"
#include "src/kernels/rocm/gemm/tiled.hpp"

namespace gufo::hip::attention {

// The map supplies monotone key bounds and one KV head for 16 successive
// queries. Scores and normalization stay in F32; WMMA consumes F16 P and V.
template<unsigned Width, class Map>
__global__ void WmmaRows(Map map, unsigned rows) {
  static_assert(Width % 16 == 0);
  constexpr unsigned fragments = Width / 16;
  const unsigned lane = threadIdx.x % 32, index = lane % 16, half = lane / 16;
  const unsigned wave = threadIdx.x / 32;
  const unsigned base = (blockIdx.x * 4 + wave) * 16;
  if (base >= rows)
    return;
  const unsigned head = blockIdx.y;
  auto row = map(min(base + index, rows - 1), head, 0);
  const int start = map(base, head, 0).Begin();
  const int end = map(min(base + 15, rows - 1), head, 0).End();
  const int first = row.Begin(), last = row.End();
  gemm::HalfFragment q[fragments];
  gemm::Fragment output[fragments]{};
#pragma unroll
  for (unsigned f = 0; f < fragments; ++f)
#pragma unroll
    for (unsigned j = 0; j < 16; ++j)
      q[f][j] = _Float16(row.Query(f * 16 + j));
  float maximum = row.Sink();
  float denominator = maximum == -INFINITY ? 0.F : 1.F;
  __shared__ volatile float tile[4][16][16];
  for (int k = start; k < end; k += 16) {
    gemm::Fragment dots{};
#pragma unroll
    for (unsigned f = 0; f < fragments; ++f) {
      gemm::HalfFragment keys;
#pragma unroll
      for (unsigned j = 0; j < 16; ++j)
        keys[j] = k + int(index) < end
                      ? _Float16(row.Key(k + index, f * 16 + j))
                      : _Float16(0);
      dots = gemm::Accumulate<false>(q[f], keys, dots);
    }
#pragma unroll
    for (unsigned i = 0; i < 8; ++i)
      tile[wave][2 * i + half][index] = dots[i];
    __builtin_amdgcn_wave_barrier();
    float scores[16], next = maximum;
#pragma unroll
    for (unsigned j = 0; j < 16; ++j) {
      const int pos = k + j;
      scores[j] = pos >= first && pos < last
                      ? row.Score(tile[wave][index][j], pos)
                      : -INFINITY;
      next = fmaxf(next, scores[j]);
    }
    const float correction = SoftmaxScale(maximum, next);
    denominator *= correction;
    maximum = next;
    gemm::HalfFragment probabilities;
#pragma unroll
    for (unsigned j = 0; j < 16; ++j) {
      const float p = SoftmaxScale(scores[j], next);
      probabilities[j] = _Float16(p);
      denominator += p;
    }
#pragma unroll
    for (unsigned f = 0; f < fragments; ++f) {
      gemm::HalfFragment v;
#pragma unroll
      for (unsigned j = 0; j < 16; ++j)
        v[j] = k + int(j) < end ? _Float16(row.Value(k + j, f * 16 + index))
                                : _Float16(0);
#pragma unroll
      for (unsigned i = 0; i < 8; ++i)
        output[f][i] *= __shfl(correction, 2 * i + half, 32);
      output[f] = gemm::Accumulate<false>(probabilities, v, output[f]);
    }
  }
#pragma unroll
  for (unsigned i = 0; i < 8; ++i) {
    const unsigned qindex = 2 * i + half;
    const unsigned token = base + qindex;
    const float z = __shfl(denominator, qindex, 32);
    const float m = __shfl(maximum, qindex, 32);
    if (token < rows) {
      auto destination = map(token, head, 0);
#pragma unroll
      for (unsigned f = 0; f < fragments; ++f)
        destination.Store(f * 16 + index, output[f][i], m, z);
    }
  }
}

template<unsigned Width, class Map>
void LaunchWmmaRows(Map map, unsigned rows, unsigned heads,
                    hipStream_t stream) {
  if (rows && heads)
    WmmaRows<Width>
        <<<dim3((rows + 63) / 64, heads), 128, 0, stream>>>(map, rows);
}

}  // namespace gufo::hip::attention
