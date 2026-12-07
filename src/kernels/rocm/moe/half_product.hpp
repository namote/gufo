#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

#include "src/kernels/rocm/gemm/tiled.hpp"
#include "src/kernels/rocm/w8a8/block_dot.hpp"

namespace gufo::hip::moe {

using HalfFragment = _Float16 __attribute__((ext_vector_type(16)));
using FloatFragment = float __attribute__((ext_vector_type(8)));

struct HalfItem {
  int expert, first;
  unsigned rows;
};

struct HalfItems {
  const void* weights;
  const _Float16* input;
  const int* count;
  const int* expert;
  const int* first;
  const int* rows;
  const int* input_index;     // optional gather of the item rows
  std::size_t expert_stride;  // bytes
  __device__ unsigned Size() const { return *count; }
  __device__ HalfItem operator()(unsigned i) const {
    return {expert[i], first[i], unsigned(rows[i])};
  }
};

// Dense tokens form regular tiles and need no uploaded routing table.
struct RegularHalfItems {
  const void* weights;
  const _Float16* input;
  unsigned tokens, tile;
  static constexpr size_t expert_stride = 0;
  static constexpr const int* input_index = nullptr;
  __host__ __device__ unsigned Size() const {
    return (tokens + tile - 1) / tile;
  }
  __device__ HalfItem operator()(unsigned i) const {
    const unsigned first = i * tile;
    return {0, int(first), min(tile, tokens - first)};
  }
};

struct DenseRows {
  static constexpr int kProducts = 1;
  float* y;
  int stride;
  __device__ void Store(int, unsigned t, unsigned c, float value) const {
    y[std::size_t{t} * stride + c] = value;
  }
};

struct IndexedQ8Weights {
  __device__ HalfFragment operator()(const void* base, unsigned channels,
                                     unsigned col, unsigned k, unsigned b,
                                     unsigned h, unsigned product) const {
    const auto* weights = static_cast<const Q8_0Block*>(base);
    return Q8HalfWeights<16>(
        weights[(std::size_t(product) * channels + col) * (k / 32) + b],
        h * 16);
  }
};

// Eight wave32s cover 64 output channels and up to 128 input rows per item.
// Each wave reuses two weight fragments across two 16-token tiles. Both K16
// halves use the same stored Q8 scale. The half conversion precedes WMMA.
template<unsigned ColumnGroups = 2, unsigned TokenTiles = 2, class Items,
         class Output, class Weights = IndexedQ8Weights>
__global__ __launch_bounds__(256) void IndexedHalfGemm(Items items, Output out,
                                                       unsigned channels,
                                                       unsigned k,
                                                       Weights load) {
  static_assert(8 % ColumnGroups == 0 && (TokenTiles == 1 || TokenTiles == 2));
  constexpr unsigned tile_cols = ColumnGroups * 32, wave_rows = TokenTiles * 16;
  const unsigned tiles = (channels + tile_cols - 1) / tile_cols,
                 blocks = k / 32;
  const unsigned lane = threadIdx.x % 32, wave = threadIdx.x / 32;
  for (unsigned item = blockIdx.y * (gridDim.x / tiles) + blockIdx.x / tiles;
       item < items.Size(); item += gridDim.y * (gridDim.x / tiles)) {
    const auto [expert, first, count] = items(item);
    const auto* weights = static_cast<const std::uint8_t*>(items.weights) +
                          expert * items.expert_stride;
    const unsigned col0 = (blockIdx.x % tiles) * tile_cols +
                          (wave % ColumnGroups) * 32 + lane % 16;
    for (unsigned row0 = (wave / ColumnGroups) * wave_rows; row0 < count;
         row0 += (8 / ColumnGroups) * wave_rows) {
      const unsigned row = row0 + lane % 16;
      const _Float16* inputs[TokenTiles];
#pragma unroll
      for (unsigned t = 0; t < TokenTiles; ++t) {
        const unsigned token = first + min(row + t * 16, count - 1);
        const int src =
            items.input_index ? items.input_index[token] : int(token);
        inputs[t] = src >= 0 ? items.input + std::size_t(src) * k : nullptr;
      }
      FloatFragment sums[Output::kProducts][2][TokenTiles]{};
      for (unsigned b = 0; b < blocks; ++b) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          HalfFragment a[TokenTiles]{};
#pragma unroll
          for (unsigned t = 0; t < TokenTiles; ++t)
            if (inputs[t])
              __builtin_memcpy(&a[t], inputs[t] + b * 32 + h * 16,
                               sizeof(HalfFragment));
#pragma unroll
          for (unsigned c = 0; c < 2; ++c) {
            const unsigned col = min(col0 + c * 16, channels - 1);
#pragma unroll
            for (unsigned p = 0; p < Output::kProducts; ++p) {
              const auto w = load(weights, channels, col, k, b, h, p);
#pragma unroll
              for (unsigned t = 0; t < TokenTiles; ++t)
                sums[p][c][t] = ::gufo::hip::gemm::Accumulate<false>(
                    a[t], w, sums[p][c][t]);
            }
          }
        }
      }
#pragma unroll
      for (unsigned c = 0; c < 2; ++c) {
        const unsigned col = col0 + c * 16;
        if (col >= channels)
          continue;
#pragma unroll
        for (unsigned t = 0; t < TokenTiles; ++t) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const unsigned row_index = row0 + t * 16 + i * 2 + lane / 16;
            if (row_index < count) {
              if constexpr (Output::kProducts == 1)
                out.Store(expert, first + row_index, col, sums[0][c][t][i]);
              else
                out.Store(expert, first + row_index, col, sums[0][c][t][i],
                          sums[1][c][t][i]);
            }
          }
        }
      }
    }
  }
}

}  // namespace gufo::hip::moe
