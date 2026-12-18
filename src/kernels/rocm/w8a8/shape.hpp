#pragma once
#include <cstddef>

namespace gufo::hip::w8a8 {
enum class Tile { kNarrow, kWide, kWave64Square, kWave64Rows, kMedium };

// Wide, row-aligned projections amortize the wave64 staging. A deep reduction
// on a long prompt uses four row groups to reuse each activation tile.
constexpr Tile SelectTile(std::size_t tokens, std::size_t rows, std::size_t k) {
  if (tokens >= 96 && rows >= 1024 && rows % 128 == 0 && k % 256 == 0 &&
      k >= 1024) {
    if (tokens >= 1024 && k / 2 > rows)
      return Tile::kWave64Rows;
    if (rows >= k)
      return Tile::kWave64Square;
  }
  if (tokens < 96)
    return Tile::kMedium;
  return rows <= 512 ? Tile::kNarrow : Tile::kWide;
}

// A Q8_0 prefill projection with at least 1536 outputs over at least 256
// rows takes the Q8_0 x F16 tile GEMM (Q8HalfGemm: F16 activation rows,
// weights decoded to F16 as they are staged, F32 accumulation) instead of
// the W8A8 tiles. gfx1151 runs int8 and F16 WMMA at the same rate (57.0 /
// 55.3 TOPS), and the int8 route rescales every K32 block of every output
// in VALU (convert, multiply, add: 3 VALU per output element per K32 beside
// 2 WMMA per 16x16 tile), which the F16 route does not; its 256x128 tiles
// win from 1536 outputs. Measured (KNOWHOW "W8A8 prefill GEMM against the
// Q8_0 x F16 tiles"): 2048 rows 16896x3072 6.58 -> 5.52 ms, 3072x4096 1.77
// -> 1.49, 3072x768 0.38 -> 0.28; fewer outputs (768, 640, 512) or fewer
// than 256 rows keep W8A8.
constexpr bool Q8HalfTiles(std::size_t tokens, std::size_t rows) {
  return tokens >= 256 && rows >= 1536;
}

constexpr bool SwiGluTiledShape(std::size_t tokens, std::size_t rows) {
  return tokens >= 96 && rows != 0 && rows % 128 == 0;
}

constexpr bool SiluHalfShape(std::size_t rows, std::size_t k) {
  return rows != 0 && rows % 64 == 0 && k != 0 && k % 32 == 0;
}
constexpr bool SiluQ8Shape(std::size_t rows, std::size_t k) {
  return rows != 0 && rows % 32 == 0 && k != 0 && k % 32 == 0;
}
}  // namespace gufo::hip::w8a8
