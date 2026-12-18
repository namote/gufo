#pragma once

#include <cstdint>

namespace gufo::hip::moe {
/// The softmax router's widest instance and its shared choice array.
constexpr bool RouterTopKShape(std::uint32_t experts, std::uint32_t used) {
  return experts && experts <= 1024 && used && used <= 32 && used <= experts;
}

// A routed row stripe (several output rows per wave, inputs loaded once per
// K32 unit) needs enough row blocks over all entries to fill the compute
// units; it is measured up to one K32 unit per lane (K <= 1024).
constexpr bool RoutedRowStripeGrid(unsigned entries, unsigned blocks,
                                   unsigned k, unsigned compute_units) {
  return k <= 32 * 32 && std::uint64_t{entries} * blocks >= compute_units;
}

// Rows per wave of that stripe, and the lanes of a staged Q5_1 row: a row's
// K32 units fit the 16-lane half wave up to K512 (lanes 16-31 take the odd
// rows), else the whole wave. Measured (us per launch, AR / 4-row verify):
// Q8_0 K=640 four rows 108.4 / 315, two rows 88.9 / 245; Q5_K K=512 four
// rows 29.1 / 75.4, two rows 29.1 / 84.8 (KNOWHOW).
constexpr bool HalfWaveRowStripe(unsigned k) {
  return k <= 16 * 32;
}

// Row blocks a routed job runs back to back in the RowGemm raster before
// the next job: narrow blocks (at most kRoutedBandRows / 8 rows, the paired
// gate/up with two waves) run kRoutedBandRows rows per job; wider blocks keep
// one block per job. Measured on fng serialized verify traces, us per launch
// at 2/4/8 rows (KNOWHOW): Q4_K gate/up pair (2-row blocks) one block
// 165/326/543, 8 blocks 153/244/422, 16 blocks 154/245/418, every block of a
// job 148/242/458; Q5_1 down (32-row blocks) one block 104/164/288, 8 blocks
// 107/173/316; Q8_0 down (16-row blocks) one block 140/245/410, two
// 143/249/435.
constexpr unsigned kRoutedBandRows = 32;
constexpr unsigned RoutedRowBand(unsigned block_rows) {
  return block_rows * 8 <= kRoutedBandRows ? kRoutedBandRows / block_rows : 1;
}

// Inputs per routed MXFP4 row (core/quant/mxfp4.hpp) the MXFP4 kernels
// accept: whole 256-value runs, so every row starts 8-byte aligned
// (17K/32 + 8 bytes) and a wave's 32 lanes take 8 values apiece.
inline constexpr unsigned kMxfp4RowUnit = 256;
constexpr bool Mxfp4RowShape(unsigned k) {
  return k && k % kMxfp4RowUnit == 0;
}

// A staged routed projection (ggml StagedRows) keeps one block's K32 int8
// input codes in LDS: K a multiple of 32, at most kStagedUnits units
// (2.5 KB).
constexpr unsigned kStagedUnits = 64;
constexpr bool StagedRowShape(unsigned k) {
  return k && k % 32 == 0 && k / 32 <= kStagedUnits;
}

}  // namespace gufo::hip::moe
