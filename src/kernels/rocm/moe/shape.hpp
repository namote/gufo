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

}  // namespace gufo::hip::moe
