#pragma once

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>

#include <cstddef>

#include "src/kernels/rocm/sync.hpp"

namespace gufo::hip::gemm {

template<unsigned Width, class W, class X>
__device__ __forceinline__ float DotStrip(const W* w, const X* x,
                                          float result) {
#pragma clang fp reassociate(off) contract(off)
#pragma unroll
  for (unsigned i = 0; i < Width; ++i)
    result = __builtin_fmaf(float(w[i]), float(x[i]), result);
  return result;
}

template<class T, unsigned Width, bool Whole = false>
__device__ __forceinline__ void ReadDotStrip(const T* row, unsigned col,
                                             unsigned k, T (&out)[Width]) {
  if (Whole || k - col >= Width)
    __builtin_memcpy(out, row + col, sizeof(out));
  else
    for (unsigned j = 0; j < Width; ++j)
      out[j] = j < k - col ? row[col + j] : T{};
}

// Grouped inputs reuse the loaded weight strips across their token rows.
// Fused producers use short strips to issue more reads at the same time.
template<unsigned Tokens, unsigned Strips = 1, unsigned Width = 8,
         bool ChainAcrossStrips = Width == 4, bool Whole = false, class W,
         class X>
__device__ __forceinline__ void RowDots(const W* weights, const X* input,
                                        unsigned k, size_t stride,
                                        unsigned count, float (&sums)[Tokens]) {
#pragma clang fp reassociate(off) contract(off)
  constexpr unsigned wave_strip = 32 * Width;
  if constexpr (!Whole && Strips > 1)
    if (k % (Strips * wave_strip) == 0)
      return RowDots<Tokens, Strips, Width, ChainAcrossStrips, true>(
          weights, input, k, stride, count, sums);
  const unsigned lane = threadIdx.x % 32;
#pragma unroll
  for (unsigned tok = 0; tok < Tokens; ++tok)
    sums[tok] = 0;
  for (unsigned base = Whole ? 0 : lane * Width; base < k;
       base += Strips * wave_strip) {
    const unsigned col = Whole ? base + lane * Width : base;
    const auto read = [&]<class T>(const T* row, T(&parts)[Strips][Width]) {
#pragma unroll
      for (unsigned s = 0; s < Strips; ++s)
        if (Whole || s == 0 || s * wave_strip < k - col)
          ReadDotStrip<T, Width, Whole>(row, col + s * wave_strip, k, parts[s]);
    };
    W w[Strips][Width];
    read(weights, w);
#pragma unroll
    for (unsigned tok = 0; tok < Tokens; ++tok) {
      if (tok >= count)
        continue;
      X values[Strips][Width];
      read(input + tok * stride, values);
      if constexpr (Strips > 1)
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (unsigned s = 0; s < Strips; ++s)
        if (Whole || s == 0 || s * wave_strip < k - col) {
          if constexpr (ChainAcrossStrips)
            sums[tok] = DotStrip<Width>(w[s], values[s], sums[tok]);
          else
            sums[tok] += DotStrip<Width>(w[s], values[s], 0);
        }
    }
  }
#pragma unroll
  for (unsigned t = 0; t < Tokens; ++t)
    if (t < count)
      sums[t] = WaveSum(sums[t]);
}

template<class Map>
__host__ __device__ constexpr unsigned RowChannels() {
  if constexpr (requires { Map::kChannels; })
    return Map::kChannels;
  return 8;
}

template<unsigned Tokens, class Map>
__global__ __launch_bounds__(256) void RowGemm(Map map, unsigned tokens,
                                               unsigned rows, unsigned k) {
  constexpr unsigned channels = RowChannels<Map>();
  const unsigned row = blockIdx.x * channels, t = blockIdx.y * Tokens;
  const auto count = min(Tokens, tokens - t);
  if constexpr (requires { Map::kIndexed; }) {
    map.template ProjectIndexed<Tokens>(blockIdx.y * (blockDim.x / 32),
                                        blockIdx.x, k);
  } else if constexpr (channels > 8) {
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
  static constexpr unsigned kChannels = 4;
  const W* w;
  const X* x;
  Y* y;
  size_t ldx, ldy;
  Output output{};
  template<unsigned Tokens>
  __device__ void Project(unsigned r, unsigned t, unsigned n,
                          unsigned k) const {
    float sums[Tokens];
    RowDots<Tokens>(w + size_t(r) * k, x + size_t(t) * ldx, k, ldx, n, sums);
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

template<unsigned Tile = 4, class Map>
void LaunchRowMap(Map map, unsigned tokens, unsigned rows, unsigned k,
                  hipStream_t stream) {
  if (!tokens || !rows)
    return;
  unsigned channels = RowChannels<Map>();
  if constexpr (requires { Map::kIndexed; })
    channels = map.Channels(k);
  const unsigned threads = 32 * (channels < 8 ? channels : 8);
  if constexpr (requires { Map::kIndexed; })
    channels *= Map::kRowsPerWave;
  const unsigned blocks = 1 + (rows - 1) / channels;
  if constexpr (requires { Map::kIndexed; })
    RowGemm<Tile>
        <<<dim3(tokens, blocks), threads, 0, stream>>>(map, tokens, rows, k);
  else if (tokens == 1)
    RowGemm<1><<<blocks, threads, 0, stream>>>(map, tokens, rows, k);
  else
    RowGemm<Tile>
        <<<dim3(blocks, 1 + (tokens - 1) / Tile), threads, 0, stream>>>(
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
