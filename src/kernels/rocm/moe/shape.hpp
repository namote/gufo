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

}  // namespace gufo::hip::moe
