#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
namespace gufo::hip::moe {
inline constexpr unsigned kWaveTileAssignments = 256;
constexpr std::size_t BucketCapacity(std::size_t pairs, unsigned experts,
                                     unsigned height) {
  // One slot makes an expert nonempty; every additional tile needs height
  // more slots. This maximum is attained by putting all extra rows in one
  // expert.
  const auto active = std::min<std::size_t>(pairs, experts);
  return active + (pairs - active) / height;
}
// The narrow tile covers lightly occupied experts. The wider 48-row tile
// amortizes weight decoding when the mean bucket reaches 16 assignments.
constexpr unsigned HalfTileRows(unsigned pairs, unsigned experts, bool wide) {
  return wide ? 128u : size_t(pairs) >= size_t(16) * experts ? 48u : 16u;
}
/// One expert submatrix at [first, first + count) in packed row order.
struct Bucket {
  unsigned expert, count, first;
};
static_assert(sizeof(Bucket) == 3 * sizeof(std::int32_t));
struct RouteTile {
  unsigned expert, count;
  unsigned slots[8];
};
/// Tile height for a pass of `rows` tokens: a token routes to distinct
/// experts, so no expert has more than `rows` assignments and taller tiles
/// only carry dead accumulators in the tile GEMVs.
constexpr unsigned RouteTileRows(unsigned rows) {
  return std::min<unsigned>(rows, sizeof(RouteTile::slots) / sizeof(unsigned));
}
}  // namespace gufo::hip::moe
