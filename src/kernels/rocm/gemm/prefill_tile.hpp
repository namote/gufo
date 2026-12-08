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

inline constexpr unsigned kDenseTrellisTokens = 256;
constexpr bool StageTrellisWeights(std::size_t rows) {
  return rows > kDenseTrellisTokens;
}
}  // namespace gufo::hip::gemm
