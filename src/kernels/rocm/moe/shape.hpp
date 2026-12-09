#pragma once

#include <cstdint>

namespace gufo::hip::moe {
/// The softmax router's widest instance and its shared choice array.
constexpr bool RouterTopKShape(std::uint32_t experts, std::uint32_t used) {
  return experts && experts <= 1024 && used && used <= 32 && used <= experts;
}

constexpr bool RoutedStripeGrid(unsigned pairs, unsigned used, unsigned blocks,
                                unsigned compute_units) {
  return pairs > used && std::uint64_t{pairs} * blocks >= compute_units;
}

// A routed row stripe (several output rows per wave, inputs loaded once per
// K32 unit) needs enough row blocks over all entries to fill the compute
// units; it is measured up to one K32 unit per lane (K <= 1024).
constexpr bool RoutedRowStripeGrid(unsigned entries, unsigned blocks,
                                   unsigned k, unsigned compute_units) {
  return k <= 32 * 32 && std::uint64_t{entries} * blocks >= compute_units;
}

// Rows per wave of that stripe: four while a row's K32 units fit half a wave
// (lanes 16-31 take the odd rows), two when a row spans the whole wave.
// Measured (us per launch, AR / 4-row verify): Q8_0 K=640 four rows
// 108.4 / 315, two rows 88.9 / 245; Q5_K K=512 four rows 29.1 / 75.4, two
// rows 29.1 / 84.8 (KNOWHOW).
constexpr bool HalfWaveRowStripe(unsigned k) {
  return k <= 16 * 32;
}

}  // namespace gufo::hip::moe
