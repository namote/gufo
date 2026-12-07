#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>

namespace gufo::families::vision {

template<class Real, class Size>
std::pair<Size, Size> FitPatchBudget(Size width, Size height, Size step,
                                     std::uint64_t pixels) {
  const Real scale = std::sqrt(Real(width) * Real(height) / Real(pixels));
  const auto align = [&](Size side) {
    return std::max(step, Size(std::floor(Real(side) / scale / step)) * step);
  };
  return {align(width), align(height)};
}

}  // namespace gufo::families::vision
