#ifndef GUFO_TESTS_CORE_QUANT_EXL3_ROTATION_HPP_
#define GUFO_TESTS_CORE_QUANT_EXL3_ROTATION_HPP_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>

#include "src/core/quant/exl3/format.hpp"

namespace gufo::test {
// A stored half can differ by one rounding bin. Subnormals have uniform
// spacing 2^-24; normal values have ten explicit significand bits.
inline void CheckExl3Half(double expected, std::uint16_t observed,
                          const char* stage) {
  const double value = quant::exl3::HalfToDouble(observed);
  if (!std::isfinite(value) || !std::isfinite(expected))
    throw std::runtime_error(std::string(stage) + " has nonfinite rotation");
  const auto power =
      expected == 0 ? -24 : std::max(-24, std::ilogb(std::abs(expected)) - 10);
  if (std::abs(value - expected) > std::ldexp(1., power))
    throw std::runtime_error(std::string(stage) + " differs from CPU rotation");
}
inline void CheckExl3Half(std::span<const std::uint16_t> expected,
                          std::span<const std::uint16_t> observed,
                          const char* stage) {
  if (expected.size() != observed.size())
    throw std::runtime_error(stage);
  for (std::size_t i = 0; i < expected.size(); ++i)
    CheckExl3Half(quant::exl3::HalfToDouble(expected[i]), observed[i], stage);
}
}  // namespace gufo::test
#endif
