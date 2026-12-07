#pragma once

#include "src/kernels/rocm/gemm/tiled.hpp"
#include "src/kernels/rocm/w8a8/block_dot.hpp"

// Packed Q8_0 weight rows decoded to F16 before the dense F16 product.
namespace gufo::hip::gemm {
template<class Output, bool Interleave = false>
struct Q8HalfTile : Output {
  const Q8_0Block* w;
  const __half* x;
  unsigned rows, tokens, blocks, first_row;
  std::size_t ldx;
  __device__ Q8HalfTile Get(unsigned row, unsigned) const {
    auto tile = *this;
    tile.first_row = row;
    return tile;
  }
  __device__ const Q8_0Block& Block(unsigned row, unsigned c) const {
    if constexpr (Interleave)
      row = (row % 4) * (rows / 4) + row / 4;
    return w[std::size_t{row} * blocks + c / 32];
  }
  __device__ Q8HalfStrip<8> FetchWeight8(unsigned r, unsigned c) const {
    return Q8HalfStrip<8>::Fetch(Block(r, c), c % 32);
  }
  __device__ Q8HalfStrip<32> FetchWeight32(unsigned r, unsigned c) const {
    return Q8HalfStrip<32>::Fetch(Block(r, c), 0);
  }
  __device__ uint4 Activation8(unsigned, unsigned t, unsigned c) const {
    uint4 strip;
    __builtin_memcpy(&strip, x + t * ldx + c, sizeof(strip));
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
