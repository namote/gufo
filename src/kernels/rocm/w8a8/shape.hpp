#pragma once
#include <cstddef>

namespace gufo::hip::w8a8 {
enum class Tile { kShort, kNarrow, kWide, kWave64Square, kWave64Rows, kMedium };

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
  if (tokens <= 8)
    return Tile::kShort;
  if (tokens < 96)
    return Tile::kMedium;
  return rows <= 512 ? Tile::kNarrow : Tile::kWide;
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
