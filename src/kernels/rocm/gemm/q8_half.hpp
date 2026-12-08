#pragma once

#include "src/kernels/rocm/gemm/tiled.hpp"
#include "src/kernels/rocm/w8a8/block_dot.hpp"

// Packed Q8_0 weight rows decoded to F16 before the dense F16 product.
namespace gufo::hip::gemm {
template<class Output, bool Interleave = false>
struct Q8HalfTile : Output {
  static constexpr bool kQ8Fp32 = std::is_same_v<Output, LinearOutput<float>>;
  const Q8_0Block* w;
  const __half* x;
  unsigned rows, tokens, blocks, first_row;
  std::size_t ldx;
  __device__ Q8HalfTile Get(unsigned row, unsigned) const {
    auto tile = *this;
    tile.first_row = row;
    return tile;
  }
  template<int Width>
  __device__ Q8HalfStrip<Width> FetchWeight(unsigned row, unsigned c) const {
    row = min(row, rows - 1);
    if constexpr (Interleave)
      row = (row % 4) * (rows / 4) + row / 4;
    const auto* base = w + std::size_t{row} * blocks;
    return Q8HalfStrip<Width>::Fetch(base[c / 32], c % 32);
  }
  template<int Width>
  __device__ auto FetchActivation(unsigned t, unsigned c) const {
    std::array<uint4, Width / 8> strip;
    __builtin_memcpy(&strip, (x + t * ldx) + c, sizeof(strip));
    return strip;
  }
  __device__ void Store(Fragment acc, unsigned t, unsigned r) const {
    Output::Write(acc, t, r, tokens, rows);
  }
};

template<int Rows, int Tokens, int RowWaves, int TokenWaves,
         bool Interleave = false, class Output>
void LaunchQ8Half(const void* w, const __half* x, unsigned tokens, unsigned m,
                  unsigned k, std::size_t ldx, Output out, hipStream_t stream) {
  const Q8HalfTile<Output, Interleave> tile{
      out, static_cast<const Q8_0Block*>(w), x, m, tokens, k / 32, 0, ldx};
  LaunchTileGemm<false, Rows, Tokens, RowWaves, TokenWaves>(
      tile, k, std::size_t{tile.blocks} * sizeof(Q8_0Block),
      std::size_t{k} * sizeof(__half), stream);
}

template<class Output>
void LaunchQ8HalfPrefill(const void* w, const __half* x, unsigned tokens,
                         unsigned rows, unsigned k, std::size_t ldx,
                         Output output, hipStream_t stream) {
  DispatchHalfPrefill(tokens, rows,
                      [&]<int Rows, int Tokens, int RowWaves, int TokWaves>() {
                        LaunchQ8Half<Rows, Tokens, RowWaves, TokWaves>(
                            w, x, tokens, rows, k, ldx, output, stream);
                      });
}
}  // namespace gufo::hip::gemm
