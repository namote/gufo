#pragma once

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <type_traits>

namespace gufo::hip::gemm {

template<unsigned Width, class W, class X>
__device__ __forceinline__ float DotStrip(const W* w, const X* x,
                                          float result) {
#pragma unroll
  for (unsigned i = 0; i < Width; ++i)
    result = __builtin_fmaf(float(w[i]), float(x[i]), result);
  return result;
}

template<class T, unsigned Width>
__device__ __forceinline__ void ReadDotStrip(const T* row, unsigned col,
                                             unsigned k, T (&out)[Width]) {
  if (k - col >= Width)
    __builtin_memcpy(out, row + col, sizeof(out));
  else
    for (unsigned j = 0; j < Width; ++j)
      out[j] = j < k - col ? row[col + j] : T{};
}

// Grouped inputs reuse the loaded weight strips across their token rows.
// Fused producers use short strips to issue more reads at the same time.
template<unsigned Tokens, unsigned Strips = 1, unsigned Width = 8,
         bool ChainAcrossStrips = Width == 4, class W, class Inputs>
__device__ __forceinline__ void RowDotsFrom(const W* weights, Inputs input,
                                            unsigned k, unsigned count,
                                            float (&sums)[Tokens]) {
  using X = std::remove_cvref_t<decltype(*input(0))>;
  constexpr unsigned wave_strip = 32 * Width;
  const unsigned lane = threadIdx.x % 32;
  for (unsigned tok = 0; tok < Tokens; ++tok)
    sums[tok] = 0;
  for (unsigned col = lane * Width; col < k; col += Strips * wave_strip) {
    W w[Strips][Width];
#pragma unroll
    for (unsigned s = 0; s < Strips; ++s)
      if (s == 0 || s * wave_strip < k - col)
        ReadDotStrip(weights, col + s * wave_strip, k, w[s]);
    for (unsigned tok = 0; tok < Tokens; ++tok) {
      if (tok >= count)
        break;
      const X* x = input(tok);
      X values[Strips][Width];
#pragma unroll
      for (unsigned s = 0; s < Strips; ++s)
        if (s == 0 || s * wave_strip < k - col)
          ReadDotStrip(x, col + s * wave_strip, k, values[s]);
      if constexpr (Strips > 1)
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (unsigned s = 0; s < Strips; ++s)
        if (s == 0 || s * wave_strip < k - col) {
          if constexpr (ChainAcrossStrips)
            sums[tok] = DotStrip<Width>(w[s], values[s], sums[tok]);
          else
            sums[tok] += DotStrip<Width>(w[s], values[s], 0);
        }
    }
  }
  for (unsigned t = 0; t < count; ++t)
#pragma unroll
    for (int off = 16; off; off /= 2)
      sums[t] += __shfl_xor(sums[t], off, 32);
}

template<unsigned Tokens, unsigned Strips = 1, unsigned Width = 8,
         bool ChainAcrossStrips = Width == 4, class W, class X>
__device__ __forceinline__ void RowDots(const W* weights, const X* input,
                                        unsigned k, size_t stride,
                                        unsigned count, float (&sums)[Tokens]) {
  RowDotsFrom<Tokens, Strips, Width, ChainAcrossStrips>(
      weights, [&](unsigned t) { return input + t * stride; }, k, count, sums);
}

template<class W, class X>
__device__ __forceinline__ float RowDot(const W* w, const X* x, unsigned k) {
  float sum[1];
  RowDots(w, x, k, 0, 1, sum);
  return sum[0];
}

template<class Map>
__host__ __device__ constexpr unsigned RowChannels() {
  if constexpr (requires { Map::kCooperativeChannels; })
    return Map::kCooperativeChannels;
  return 8;
}

template<unsigned Tokens, class Map>
__global__ __launch_bounds__(256) void RowGemm(Map map, unsigned tokens,
                                               unsigned rows, unsigned k) {
  constexpr bool indexed = requires { Map::kIndexed; };
  const unsigned row = (indexed ? blockIdx.y : blockIdx.x) * RowChannels<Map>();
  const unsigned t = (indexed ? blockIdx.x : blockIdx.y) * Tokens;
  const auto count = min(Tokens, tokens - t);
  if constexpr (RowChannels<Map>() > 8) {
    map.template ProjectGroup<Tokens>(row, t, count, k);
  } else if (const unsigned r = row + threadIdx.x / 32; r < rows) {
    map.template Project<Tokens>(r, t, count, k);
  }
}

struct Identity {
  __device__ float operator()(float v) const { return v; }
};

template<class W, class X, class Output = Identity, class Y = float>
struct LinearRows {
  const W* w;
  const X* x;
  Y* y;
  size_t ldx, ldy;
  Output output{};
  template<unsigned Tokens>
  __device__ void Project(unsigned r, unsigned t, unsigned n,
                          unsigned k) const {
    float sums[Tokens];
    RowDots(w + size_t(r) * k, x + size_t(t) * ldx, k, ldx, n, sums);
    if (threadIdx.x % 32 == 0) {
      for (unsigned j = 0; j < n; ++j) {
        if constexpr (requires { output(r, sums[j]); })
          y[(size_t(t) + j) * ldy + r] = Y(output(r, sums[j]));
        else
          y[(size_t(t) + j) * ldy + r] = Y(output(sums[j]));
      }
    }
  }
};

template<class Map>
void LaunchRowMap(Map map, unsigned tokens, unsigned rows, unsigned k,
                  hipStream_t stream) {
  if (!tokens || !rows)
    return;
  const unsigned blocks = 1 + (rows - 1) / RowChannels<Map>();
  if (tokens == 1)
    RowGemm<1><<<blocks, 256, 0, stream>>>(map, tokens, rows, k);
  else
    RowGemm<4><<<dim3(blocks, 1 + (tokens - 1) / 4), 256, 0, stream>>>(
        map, tokens, rows, k);
}

template<class W, class X, class Output = Identity, class Y = float>
void LaunchRows(const W* w, const X* x, Y* y, unsigned tokens, unsigned rows,
                unsigned k, size_t ldx, size_t ldy, hipStream_t stream,
                Output output = {}) {
  LaunchRowMap(LinearRows<W, X, Output, Y>{w, x, y, ldx, ldy, output}, tokens,
               rows, k, stream);
}
}  // namespace gufo::hip::gemm
