#pragma once

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>

#include <cstddef>
#include <type_traits>

#include "src/kernels/rocm/gemm/row_shape.hpp"
#include "src/kernels/rocm/sync.hpp"

namespace gufo::hip::gemm {

template<unsigned Width, class W, class X>
__device__ __forceinline__ float DotStrip(const W* w, const X* x,
                                          float result) {
#pragma clang fp reassociate(off)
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
// Staged loads every token's strips before the first token's dots, so the
// token reads overlap; each token's sum keeps the one-token order.
template<unsigned Tokens, unsigned Strips = 1, unsigned Width = 8,
         bool ChainAcrossStrips = Width == 4, bool Whole = false,
         bool Staged = false, class W, class X>
__device__ __forceinline__ void RowDots(const W* weights, const X* input,
                                        unsigned k, size_t stride,
                                        unsigned count, float (&sums)[Tokens]) {
#pragma clang fp reassociate(off)
  constexpr unsigned wave_strip = 32 * Width;
  if constexpr (!Whole && Strips > 1)
    if (k % (Strips * wave_strip) == 0)
      return RowDots<Tokens, Strips, Width, ChainAcrossStrips, true, Staged>(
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
    const auto dots = [&](unsigned tok, const X(&values)[Strips][Width]) {
#pragma unroll
      for (unsigned s = 0; s < Strips; ++s)
        if (Whole || s == 0 || s * wave_strip < k - col) {
          if constexpr (ChainAcrossStrips)
            sums[tok] = DotStrip<Width>(w[s], values[s], sums[tok]);
          else
            sums[tok] += DotStrip<Width>(w[s], values[s], 0);
        }
    };
    if constexpr (Staged) {
      X values[Tokens][Strips][Width];
#pragma unroll
      for (unsigned tok = 0; tok < Tokens; ++tok)
        if (tok < count)
          read(input + tok * stride, values[tok]);
#pragma unroll
      for (unsigned tok = 0; tok < Tokens; ++tok)
        if (tok < count)
          dots(tok, values[tok]);
      continue;
    }
#pragma unroll
    for (unsigned tok = 0; tok < Tokens; ++tok) {
      if (tok >= count)
        continue;
      X values[Strips][Width];
      read(input + tok * stride, values);
      if constexpr (Strips > 1)
        __builtin_amdgcn_sched_barrier(0);
      dots(tok, values);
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

template<unsigned Tokens, class Map, bool SplitK = false>
__global__ __launch_bounds__(256) void RowGemm(Map map, unsigned tokens,
                                               unsigned rows, unsigned k) {
  constexpr unsigned waves = SplitK ? 2 : 1;
  constexpr unsigned channels = RowChannels<Map>() / waves;
  const unsigned row = blockIdx.x * channels, t = blockIdx.y * Tokens;
  const auto count = Tokens == 1 ? 1U : min(Tokens, tokens - t);
  if constexpr (requires { Map::kIndexed; }) {
    // Banded launches (map.band > 1) run jobs in bands of map.band row
    // blocks on a 1D grid: inside a band each job's row blocks are
    // consecutive (moe::RoutedRowBand). Otherwise x is the job, y the block.
    unsigned block = blockIdx.y, job = blockIdx.x;
    if (map.band > 1) {
      const unsigned blocks = gridDim.x / tokens, width = min(map.band, blocks),
                     band = blockIdx.x / (width * tokens),
                     within = blockIdx.x % (width * tokens),
                     span = min(width, blocks - band * width);
      block = band * width + within % span;
      job = within / span;
    }
    map.template ProjectIndexed<Tokens>(block * (blockDim.x / 32), job, k);
  } else if constexpr (SplitK) {
    __shared__ float tail[channels][Tokens];
    const unsigned channel = threadIdx.x / (32 * waves);
    map.template Project<Tokens, true>(row + channel, t, count, k, rows,
                                       tail[channel]);
  } else if constexpr (channels > 8) {
    map.template ProjectGroup<Tokens>(row, t, count, k);
  } else if constexpr (requires { Map::template StagedBytes<Tokens>(k); }) {
    // Every wave stages the block's shared inputs (LaunchRowMap sized the
    // dynamic LDS with the same rule).
    if (Map::template StagedBytes<Tokens>(k))
      map.template ProjectStaged<Tokens>(row + threadIdx.x / 32, t, count, k,
                                         rows);
    else if (const unsigned r = row + threadIdx.x / 32; r < rows)
      map.template Project<Tokens>(r, t, count, k);
  } else if (const unsigned r = row + threadIdx.x / 32; r < rows) {
    map.template Project<Tokens>(r, t, count, k);
  }
}

struct Identity {
  __device__ float operator()(float v) const { return v; }
};

// Wide rows (WideRowStrips > 1) read that many strips per lane step, in the
// one-strip column order; a separate instance keeps the narrow registers.
template<class W, class X, class Output = Identity, class Y = float,
         unsigned Strips = 1, bool Full = false>
struct LinearRows {
  static constexpr unsigned kChannels = 4;
  const W* w;
  const X* x;
  Y* y;
  size_t ldx, ldy;
  Output output{};
  template<unsigned Tokens, bool SplitK = false>
  __device__ void Project(unsigned r, unsigned t, unsigned n, unsigned k,
                          unsigned rows = 0, float* trailing = nullptr) const {
#pragma clang fp reassociate(off)
    const unsigned part = SplitK ? (threadIdx.x / 32) % 2 : 0;
    const unsigned depth = SplitK ? k / 2 : k, offset = part * depth;
    const bool leader = threadIdx.x % 32 == 0;
    float sums[Tokens];
    const W* row = w + size_t(r) * k + offset;
    const X* input = x + size_t(t) * ldx + offset;
    if constexpr (SplitK) {
      if (r < rows)
        RowDots<Tokens, 4, 4>(row, input, depth, ldx, n, sums);
    } else if constexpr (Strips > 1) {
      RowDots<Tokens, Strips, 8, false, true>(row, input, k, ldx, n, sums);
    } else {
      if constexpr (Full)
        n = Tokens;
      RowDots<Tokens, 1, 8, false, Full>(row, input, k, ldx, n, sums);
    }
    if constexpr (SplitK) {
      if (leader && part && r < rows)
        for (unsigned j = 0; j < n; ++j)
          trailing[j] = sums[j];
      __syncthreads();
    }
    if (leader && (!SplitK || (!part && r < rows))) {
      for (unsigned j = 0; j < n; ++j) {
        if constexpr (SplitK)
          sums[j] += trailing[j];
        if constexpr (requires { output(r, sums[j]); })
          y[(size_t(t) + j) * ldy + r] = Y(output(r, sums[j]));
        else
          y[(size_t(t) + j) * ldy + r] = Y(output(sums[j]));
      }
    }
  }
};

template<unsigned Tile = 4, bool SplitK = false, class Map>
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
  if constexpr (SplitK)
    channels /= 2;
  const unsigned blocks = 1 + (rows - 1) / channels;
  // Dynamic LDS of a map whose multi-token blocks stage shared inputs.
  std::size_t staged = 0;
  if constexpr (requires { map.template StagedBytes<Tile>(k); })
    staged = map.template StagedBytes<Tile>(k);
  if constexpr (requires { Map::kIndexed; })
    if (map.band > 1)
      RowGemm<Tile>
          <<<tokens * blocks, threads, staged, stream>>>(map, tokens, rows, k);
    else
      RowGemm<Tile><<<dim3(tokens, blocks), threads, staged, stream>>>(
          map, tokens, rows, k);
  else if (tokens == 1)
    RowGemm<1, Map, SplitK>
        <<<blocks, threads, 0, stream>>>(map, tokens, rows, k);
  else
    RowGemm<Tile, Map, SplitK>
        <<<dim3(blocks, 1 + (tokens - 1) / Tile), threads, staged, stream>>>(
            map, tokens, rows, k);
}

template<class W, class X, class Output = Identity, class Y = float>
void LaunchRows(const W* w, const X* x, Y* y, unsigned tokens, unsigned rows,
                unsigned k, size_t ldx, size_t ldy, hipStream_t stream,
                Output output = {}) {
  const LinearRows<W, X, Output, Y> map{w, x, y, ldx, ldy, output};
  if constexpr (std::is_same_v<W, __half> && std::is_same_v<X, float>) {
    if (SplitF16RowShape(rows, k)) {
      LaunchRowMap<4, true>(map, tokens, rows, k, stream);
      return;
    }
    const LinearRows<W, X, Output, Y, 1, true> full{w, x, y, ldx, ldy, output};
    switch (FullF16RowTile(tokens, k)) {
      case 8:
        return LaunchRowMap<8>(full, tokens, rows, k, stream);
      case 4:
        return LaunchRowMap<4>(full, tokens, rows, k, stream);
      case 2:
        return LaunchRowMap<2>(full, tokens, rows, k, stream);
    }
  }
  switch (WideRowStrips(k)) {
    case kWideRowStrips:
      return LaunchRowMap(
          LinearRows<W, X, Output, Y, kWideRowStrips>{w, x, y, ldx, ldy,
                                                      output},
          tokens, rows, k, stream);
    case kWideRowStrips / 2:
      return LaunchRowMap(
          LinearRows<W, X, Output, Y, kWideRowStrips / 2>{w, x, y, ldx, ldy,
                                                          output},
          tokens, rows, k, stream);
    default:
      return LaunchRowMap(map, tokens, rows, k, stream);
  }
}
}  // namespace gufo::hip::gemm
