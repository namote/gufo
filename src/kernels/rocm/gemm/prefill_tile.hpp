#pragma once

#include <cstddef>
#include <cstdint>

namespace gufo::hip::gemm {
// A contracting or square projection reuses a K16 weight panel across the
// token tile. Expanding projections can use a prepared library descriptor.
constexpr bool PreferTiledProjection(std::size_t outputs, std::size_t k) {
  return outputs > 0 && outputs <= k && k % 16 == 0;
}

constexpr bool PreferWidePlainF16(std::size_t outputs, std::size_t k) {
  return k && k % 16 == 0 && outputs && (outputs >= 4096 || k >= 8192);
}

enum class PrefillTile { kNarrow, kWide, kWideHalf, kCompact, kWeightReuse };

// A wide workgroup covers 256 tokens. When the entire grid fits on the CUs,
// use a smaller token tile to reduce the work per group. For a deep reduction
// with at most two waves of workgroups, reuse one weight tile across tokens.
constexpr PrefillTile SelectPrefillTile(std::size_t rows, std::uint32_t outputs,
                                        std::uint32_t k, unsigned compute_units,
                                        bool single_store, bool k32_stages) {
  if (rows <= 64)
    return PrefillTile::kNarrow;
  const bool full = outputs % 256 == 0;
  const auto token_tiles = 1 + (rows - 1) / 256;
  const auto row_tiles = outputs / (full ? 256 : 128);
  if (single_store && row_tiles > 0 && k > outputs) {
    if (!full && k32_stages && token_tiles <= compute_units / row_tiles)
      return PrefillTile::kCompact;
    if (full && token_tiles > 1 && k / 2 >= outputs &&
        token_tiles <= (2ULL * compute_units) / row_tiles)
      return PrefillTile::kWeightReuse;
  }
  return full ? PrefillTile::kWide : PrefillTile::kWideHalf;
}
}  // namespace gufo::hip::gemm
