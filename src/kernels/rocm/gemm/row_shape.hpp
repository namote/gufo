#pragma once

namespace gufo::hip::gemm {

// Keep two K halves for narrow, aligned F16 projections at every token width.
constexpr bool SplitF16RowShape(unsigned rows, unsigned k) {
  return rows && rows <= k / 32 && k % (2 * 32 * 8) == 0;
}

// Unsplit F16/BF16/F32 rows of whole 2048-column steps load eight 8-wide
// strips per lane at once (one strip leaves the row K-latency bound); rows
// of whole 1024-column steps only (a 3072-column router) load four; a
// shorter K keeps one strip, which the wider registers would slow.
inline constexpr unsigned kWideRowStrips = 8;
constexpr unsigned WideRowStrips(unsigned k) {
  for (unsigned strips = kWideRowStrips; strips >= 4; strips /= 2)
    if (k && k % (strips * 32 * 8) == 0)
      return strips;
  return 1;
}
constexpr bool WideRowShape(unsigned k) {
  return WideRowStrips(k) == kWideRowStrips;
}

// HIP grid.y is 16-bit.
inline constexpr unsigned kRowGridY = 65535;

// A full tile shares the weight strip across all its tokens. Keep the
// split and wide K schedules and the guarded path for partial strips.
constexpr unsigned FullF16RowTile(unsigned tokens, unsigned k) {
  if (!tokens || !k || k % (32 * 8) || WideRowShape(k))
    return 0;
  for (unsigned tile = 8; tile >= 2; tile /= 2)
    if (tokens % tile == 0 && tokens / tile <= kRowGridY)
      return tile;
  return 0;
}

}  // namespace gufo::hip::gemm
