#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/kernels/rocm/sync.hpp"

namespace gufo::hip::w8a8 {

using Words = int __attribute__((ext_vector_type(4)));
using Accumulators = int __attribute__((ext_vector_type(8)));

struct Q8Panel {
  Words low, high;
  float scale;
};

struct Q8Weights {
  static constexpr bool kHalfScales = false, kAffine = false;
  __device__ const std::uint8_t* Row(const void* weights, unsigned r,
                                     unsigned k) const {
    return static_cast<const std::uint8_t*>(weights) +
           std::size_t{r} * (k / 32) * 34;
  }
  __device__ Q8Panel Load(const std::uint8_t* row, unsigned block) const {
    const auto* p = row + std::size_t{block} * 34;
    Q8Panel result;
    __builtin_memcpy(&result.low, p + 2, sizeof(Words));
    __builtin_memcpy(&result.high, p + 18, sizeof(Words));
    result.scale = __half2float(*reinterpret_cast<const __half*>(p));
    return result;
  }
  __device__ Words LoadHalf(const std::uint8_t* row, unsigned block,
                            unsigned half) const {
    const auto* p = row + std::size_t{block} * 34 + 2 + std::size_t{half} * 16;
    Words result;
    __builtin_memcpy(&result, p, sizeof(Words));
    return result;
  }
  __device__ float LoadScale(const std::uint8_t* row, unsigned block) const {
    return __half2float(
        *reinterpret_cast<const __half*>(row + std::size_t{block} * 34));
  }
};

// A wave owns a 16-output by (16 * TokenTiles)-token WMMA tile. Waves
// partition the K32 blocks, so small batches distribute even long dot products
// across a CU, and TokenTiles = 2 reuses each weight block across up to 32
// tokens. The activation provider supplies either one scale per K32 or two per
// K16.
template<int Waves, class Matrices, class Activations, int TokenTiles = 1>
__global__ __launch_bounds__(Waves * 32) void SplitQ8Gemm(Matrices matrices,
                                                          Activations a,
                                                          unsigned tokens,
                                                          unsigned k) {
  static_assert(TokenTiles >= 1);
  const auto weights = [&] {
    if constexpr (requires { matrices.WeightLayout(); })
      return matrices.WeightLayout();
    else
      return Q8Weights{};
  }();
  using Weights = decltype(weights);
  if constexpr (requires { matrices.RunTileAux(0U, 0U); })
    if (matrices.RunTileAux(blockIdx.x, blockIdx.y * (16 * TokenTiles)))
      return;
  const auto tile = matrices(blockIdx.x);
  const unsigned lane = threadIdx.x % 32, wave = threadIdx.x / 32;
  const unsigned column = lane % 16, half = lane / 16;
  unsigned token_base = blockIdx.y * (16 * TokenTiles);
  if constexpr (requires { tile.token_count; }) {
    static_assert(TokenTiles == 1);
    tokens = tile.token_count;
    if (tokens == 0)
      return;
    token_base = 0;
  }
  unsigned token[TokenTiles];
#pragma unroll
  for (int tt = 0; tt < TokenTiles; ++tt) {
    token[tt] = min(token_base + unsigned(tt * 16) + column, tokens - 1);
    if constexpr (requires { tile.SourceToken(token[tt]); })
      token[tt] = tile.SourceToken(token[tt]);
  }
  const unsigned blocks = k / 32;
  const auto* row =
      weights.Row(tile.weights, min(column, unsigned(tile.rows) - 1), k);
  float sums[TokenTiles][8]{};
  for (unsigned block = wave; block < blocks; block += Waves) {
    // Lanes 0..15 and 16..31 share the same row and token columns; for Q8
    // weights and single-scale activations, each half-wave loads one 16B half
    // and exchanges the other via shfl_xor(16), halving global load issue.
    const auto w = [&] {
      if constexpr (requires { weights.LoadHalf(row, block, half); }) {
        const Words mine = weights.LoadHalf(row, block, half);
        Words peer;
#pragma unroll
        for (int i = 0; i < 4; ++i)
          peer[i] = XorLane(mine[i], 16);
        return Q8Panel{half == 0 ? mine : peer, half == 0 ? peer : mine,
                       weights.LoadScale(row, block)};
      } else {
        return weights.Load(row, block);
      }
    }();
    for (int p = 0; p < a.planes(); ++p) {
#pragma unroll
      for (int tt = 0; tt < TokenTiles; ++tt) {
        Words x0, x1;
        if constexpr (!Activations::kHalfScales) {
          const Words mine = a.Codes(tile.input, token[tt], block, p, half);
          Words peer;
#pragma unroll
          for (int i = 0; i < 4; ++i)
            peer[i] = XorLane(mine[i], 16);
          x0 = half == 0 ? mine : peer;
          x1 = half == 0 ? peer : mine;
        } else {
          x0 = a.Codes(tile.input, token[tt], block, p, 0);
          x1 = a.Codes(tile.input, token[tt], block, p, 1);
        }
        const float d0 = a.Scale(tile.input, token[tt], block, p, 0);
        const auto lo = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
            true, x0, true, w.low, Accumulators{}, false);
        if constexpr (Activations::kHalfScales || Weights::kHalfScales) {
          const auto hi = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
              true, x1, true, w.high, Accumulators{}, false);
          const float d1 = a.Scale(tile.input, token[tt], block, p, 1);
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const auto dx0 = __shfl(d0, i * 2 + half, 16);
            const auto dx1 = __shfl(d1, i * 2 + half, 16);
            if constexpr (Weights::kHalfScales)
              sums[tt][i] += w.scale * dx0 * float(lo[i]) +
                             w.high_scale * dx1 * float(hi[i]);
            else
              sums[tt][i] +=
                  w.scale * (dx0 * float(lo[i]) + dx1 * float(hi[i]));
          }
        } else {
          const auto dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
              true, x1, true, w.high, lo, false);
#pragma unroll
          for (int i = 0; i < 8; ++i)
            sums[tt][i] +=
                (w.scale * __shfl(d0, i * 2 + half, 16)) * float(dot[i]);
        }
        if constexpr (Weights::kAffine) {
          int qsum = 0;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            qsum = __builtin_amdgcn_sudot4(true, x0[i], true, 0x01010101, qsum,
                                           false);
            qsum = __builtin_amdgcn_sudot4(true, x1[i], true, 0x01010101, qsum,
                                           false);
          }
          const float sx = d0 * qsum;
#pragma unroll
          for (int i = 0; i < 8; ++i)
            sums[tt][i] -= w.offset * __shfl(sx, i * 2 + half, 16);
        }
      }
    }
  }
  __shared__ float partials[Waves][8][32];
#pragma unroll
  for (int tt = 0; tt < TokenTiles; ++tt) {
#pragma unroll
    for (int i = 0; i < 8; ++i)
      partials[wave][i][lane] = sums[tt][i];
    __syncthreads();
    for (unsigned cell = threadIdx.x; cell < 256; cell += blockDim.x) {
      const unsigned output_lane = cell % 32;
      const unsigned t =
          token_base + unsigned(tt * 16) + (cell / 32) * 2 + output_lane / 16;
      const unsigned r = output_lane % 16;
      if (t < tokens && r < unsigned(tile.rows)) {
        float value = 0;
#pragma unroll
        for (int split = 0; split < Waves; ++split)
          value += partials[split][cell / 32][output_lane];
        tile.Store(t, r, value);
      }
    }
    if constexpr (TokenTiles > 1)
      if (tt + 1 < TokenTiles)
        __syncthreads();
  }
}

}  // namespace gufo::hip::w8a8
