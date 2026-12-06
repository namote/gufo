#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::hip::w8a8 {

using Words = int __attribute__((ext_vector_type(4)));
using Accumulators = int __attribute__((ext_vector_type(8)));

// A wave owns a 16-output by 16-token WMMA tile. Waves partition the K32
// blocks, so small batches distribute even long dot products across a CU.
// The activation provider supplies either one scale per K32 or two per K16.
template<int Waves, class Matrices, class Activations>
__global__ __launch_bounds__(Waves * 32) void SplitQ8Gemm(Matrices matrices,
                                                          Activations a,
                                                          unsigned tokens,
                                                          unsigned k) {
  if constexpr (requires { matrices.RunTileAux(0U, 0U); })
    if (matrices.RunTileAux(blockIdx.x, blockIdx.y * 16))
      return;
  const auto tile = matrices(blockIdx.x);
  const unsigned lane = threadIdx.x % 32, wave = threadIdx.x / 32;
  const unsigned column = lane % 16, half = lane / 16;
  unsigned token_base = blockIdx.y * 16;
  if constexpr (requires { tile.token_count; }) {
    tokens = tile.token_count;
    if (tokens == 0)
      return;
    token_base = 0;
  }
  unsigned token = min(token_base + column, tokens - 1);
  if constexpr (requires { tile.SourceToken(token); })
    token = tile.SourceToken(token);
  const unsigned blocks = k / 32;
  const auto* row =
      static_cast<const std::uint8_t*>(tile.weights) +
      std::size_t{min(column, unsigned(tile.rows) - 1)} * blocks * 34;
  float sums[8]{};
  for (unsigned block = wave; block < blocks; block += Waves) {
    const auto* weight = row + std::size_t{block} * 34;
    Words w0, w1;
    __builtin_memcpy(&w0, weight + 2, sizeof(Words));
    __builtin_memcpy(&w1, weight + 18, sizeof(Words));
    const float dw = __half2float(*reinterpret_cast<const __half*>(weight));
    for (int p = 0; p < a.planes(); ++p) {
      const Words x0 = a.Codes(tile.input, token, block, p, 0);
      const Words x1 = a.Codes(tile.input, token, block, p, 1);
      const float d0 = a.Scale(tile.input, token, block, p, 0);
      const auto lo = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
          true, x0, true, w0, Accumulators{}, false);
      if constexpr (Activations::kHalfScales) {
        const auto hi = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
            true, x1, true, w1, Accumulators{}, false);
        const float d1 = a.Scale(tile.input, token, block, p, 1);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const auto dx0 = __shfl(d0, i * 2 + half, 16);
          const auto dx1 = __shfl(d1, i * 2 + half, 16);
          sums[i] += dw * (dx0 * float(lo[i]) + dx1 * float(hi[i]));
        }
      } else {
        const auto dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
            true, x1, true, w1, lo, false);
#pragma unroll
        for (int i = 0; i < 8; ++i)
          sums[i] += (dw * __shfl(d0, i * 2 + half, 16)) * float(dot[i]);
      }
    }
  }
  __shared__ float partials[Waves][8][32];
#pragma unroll
  for (int i = 0; i < 8; ++i)
    partials[wave][i][lane] = sums[i];
  __syncthreads();
  for (unsigned cell = threadIdx.x; cell < 256; cell += blockDim.x) {
    const unsigned output_lane = cell % 32;
    const unsigned t = token_base + (cell / 32) * 2 + output_lane / 16;
    const unsigned r = output_lane % 16;
    if (t < tokens && r < unsigned(tile.rows)) {
      float value = 0;
#pragma unroll
      for (int split = 0; split < Waves; ++split)
        value += partials[split][cell / 32][output_lane];
      tile.Store(t, r, value);
    }
  }
}

}  // namespace gufo::hip::w8a8
