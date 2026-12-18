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
// A prefill pass of at least this many delta sub-steps takes the chunked
// route; shorter ones keep the token-serial and row-split routes.
// Against the token-serial kernel (NemoChonk, 24 heads, three steps) the
// chunks win from 64 rows (95 against 115 us a layer) and lose about 18 us
// (serial time scaled linearly) at 43 rows, the smallest pass taking them
// (GFX1151-KNOWHOW, Mistral 5 Nano prefill). TEMPORARY(unmeasured): the
// crossover against the row-split kernel (Qwen GDN).
constexpr bool ChunkedDeltaRows(unsigned sub_steps) {
  return sub_steps >= 2 * kDeltaChunk;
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
