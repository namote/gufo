#pragma once
#include <limits>

#include "src/kernels/rocm/moe/rows.hpp"

namespace gufo::hip::moe {
// Every expert tile sees element strides and a row count, including single
// vectors. Sorted entries may include padding; source_rows can describe a
// separate activation plane. The plan binds the tile product at load.
template<class TileProduct>
bool Dispatch(Rows rows, unsigned channels, unsigned k, TileProduct product) {
  if (!channels || !k || !rows.pairs || !rows.experts || !rows.used ||
      !rows.input_divisor || (rows.ids && rows.ids_stride < rows.used))
    return false;
  if (!rows.ldx)
    rows.ldx = k;
  if (!rows.ldy)
    rows.ldy = channels;
  if (!rows.entries)
    rows.entries = rows.pairs;
  if (!rows.source_rows)
    rows.source_rows = 1 + (rows.pairs - 1) / rows.input_divisor;
  if (rows.ldx < k || (rows.pairs > 1 && rows.ldy < channels) ||
      (!rows.offsets && rows.entries != rows.pairs))
    return false;
  return product(rows);
}
inline Rows ExpertRows(unsigned tokens, unsigned experts, unsigned used,
                       const int* ids, bool zero_invalid = true) {
  const auto pairs = std::size_t(tokens) * used;
  return {.pairs = pairs <= std::numeric_limits<unsigned>::max()
                       ? unsigned(pairs)
                       : 0,
          .experts = experts,
          .used = used,
          .ids_stride = used,
          .input_divisor = used,
          .ids = ids,
          .zero_invalid = zero_invalid};
}
}  // namespace gufo::hip::moe
