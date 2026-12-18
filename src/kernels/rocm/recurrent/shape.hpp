#pragma once
#include <cstdint>

namespace gufo::hip::recurrent {
// Four FP32 values per wave lane form a 128-key register stripe.
inline constexpr unsigned kDeltaHeadTile = 32 * 4;
// The resident decode tile and the row-split prefill tile hold whole square
// heads in registers.
constexpr bool ResidentDeltaShape(unsigned keys, unsigned values) {
  return keys == kDeltaHeadTile && values == kDeltaHeadTile;
}
// Gated delta heads (gdn.hip): keys fill one stripe (four lanes per state
// row), value rows split into 32-row blocks, and one wave gates a head row
// with at most four values per lane.
constexpr bool GdnHeadShape(unsigned keys, unsigned values) {
  return keys == kDeltaHeadTile && values && values % 32 == 0 &&
         values <= kDeltaHeadTile;
}
// The chunked prefill (delta_chunks.hip) walks a pass in chunks of
// kDeltaChunk delta sub-steps (tokens x steps) per workgroup of
// kDeltaChunkValues value rows: its LDS (42 KB, three workgroups per WGP)
// holds the chunk's F16 keys and their transpose, S0, the decayed products
// and the solve.
inline constexpr unsigned kDeltaChunk = 64;
inline constexpr unsigned kDeltaChunkValues = 32;
constexpr bool ChunkedDeltaShape(unsigned keys, unsigned values) {
  return keys == kDeltaHeadTile && values && values % kDeltaChunkValues == 0;
}
// The row-split prefill tile (delta_rows.hip, GatedDeltaNet's prefill
// route) holds whole square one-step heads in registers.
constexpr bool RowSplitDeltaShape(unsigned keys, unsigned values,
                                  unsigned steps) {
  return ResidentDeltaShape(keys, values) && steps == 1;
}
// A prefill pass takes the chunks for heads the row-split tile cannot hold
// once it has six chunks of delta sub-steps (tokens x steps); shorter passes
// keep the token-serial kernel. NemoChonk (three steps), whole model, passes
// of R rows, token-serial against chunks: 64 rows 101.0 / 102.2 ms, 128
// rows 146.5 / 145.9 (tie), 192 rows 190.5 / 186.5, 512 rows 397 / 373.
// The row-split tile beats the chunks at every pass length (Qwen GDN, 64 to
// 8192 rows, 2-15 %), so they never replace it (GFX1151-KNOWHOW, "GDN
// prefill routes by measurement", 2026-12-19).
constexpr bool ChunkedDeltaRoute(unsigned keys, unsigned values, unsigned steps,
                                 unsigned sub_steps) {
  return ChunkedDeltaShape(keys, values) &&
         !RowSplitDeltaShape(keys, values, steps) &&
         sub_steps >= 6 * kDeltaChunk;
}
inline constexpr unsigned kSsmConvTaps = 4;
// The projection convolve epilogue publishes rows in these LDS groups.
inline constexpr unsigned kSsmProjectionTileTokens = 32;
// Amortize one history load over two four-tap windows. This unroll factor
// chooses work per tile; the number of tiles follows the pass length.
inline constexpr unsigned kRecurrentTileRows = 2 * kSsmConvTaps;
inline constexpr unsigned kTileDrafts = kRecurrentTileRows - 1;
// One warp prepares each token in a complete recurrence window.
constexpr bool FusedDeltaRowsShape(unsigned rows) {
  return rows >= kRecurrentTileRows;
}
constexpr unsigned RecurrentTiles(unsigned rows) {
  return rows / kRecurrentTileRows + (rows % kRecurrentTileRows != 0);
}
}  // namespace gufo::hip::recurrent
