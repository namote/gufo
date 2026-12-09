#pragma once

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>

// Launch order of output tiles for the tiled projections on gfx1151.
namespace gufo::hip::gemm {
// Leave 32 KiB of the 2 MiB gfx1151 L2 for results and other traffic.
inline constexpr std::size_t kGfx1151L2Budget = (2048 - 32) * 1024;
// Half of the 32 MiB gfx1151 MALL: activations up to this size stay cached
// while every weight group rereads them.
inline constexpr std::size_t kGfx1151MallBudget = std::size_t{16} << 20;

// Tile order: bands of token tiles; in a band, groups of weight-row tiles
// that fit L2 sweep the band's token tiles.
struct TileRaster {
  unsigned rows, tokens, group_rows, band_tokens;

  // weights and activation are the bytes of one row tile and one token tile;
  // rows and tokens are tile counts, both nonzero. Activations that fit the
  // MALL form one band, reread from the MALL by each weight group. Longer
  // prompts take bands of at most an L2 of activations: the tiles in flight
  // then cover many weight groups of a few token tiles, and each weight group
  // streams once per band instead of the whole activation once per group
  // (m 12288, k 2048, 8192 tokens: 18.4 -> 11.7 ms; band sizes 1-4 MiB within
  // 4 %, measured).
  static constexpr TileRaster For(unsigned rows, unsigned tokens,
                                  std::size_t weights, std::size_t activation) {
    const auto fit = weights && activation < kGfx1151L2Budget
                         ? (kGfx1151L2Budget - activation) / weights
                         : 0;
    const auto band = activation && activation * tokens > kGfx1151MallBudget
                          ? kGfx1151L2Budget / activation
                          : tokens;
    return {rows, tokens, unsigned(std::clamp<std::size_t>(fit, 1, rows)),
            unsigned(std::clamp<std::size_t>(band, 1, tokens))};
  }

  __host__ __device__ constexpr uint2 Get(unsigned index) const {
    if (tokens == 1)
      return {index, 0};
    const unsigned band = index / (rows * band_tokens);
    const unsigned first_token = band * band_tokens;
    const unsigned height = std::min(band_tokens, tokens - first_token);
    index -= band * rows * band_tokens;
    const unsigned span = group_rows * height;
    const unsigned group = index / span;
    const unsigned first = group * group_rows;
    const unsigned width = std::min(group_rows, rows - first);
    const unsigned offset = index - group * span;
    return {first + offset % width, first_token + offset / width};
  }
};
}  // namespace gufo::hip::gemm
