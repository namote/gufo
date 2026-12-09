#pragma once

namespace gufo::hip::gemm {

// Keep two K halves for narrow, aligned F16 projections at every token width.
constexpr bool SplitF16RowShape(unsigned rows, unsigned k) {
  return rows && rows <= k / 32 && k % (2 * 32 * 8) == 0;
}

// Unsplit F16/BF16/F32 rows of whole 2048-column steps load eight 8-wide
// strips per lane at once (one strip leaves the row K-latency bound); a
// shorter K keeps one strip, which the wider registers would slow.
inline constexpr unsigned kWideRowStrips = 8;
constexpr bool WideRowShape(unsigned k) {
  return k && k % (kWideRowStrips * 32 * 8) == 0;
}

}  // namespace gufo::hip::gemm
