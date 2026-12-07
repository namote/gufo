#include "src/core/media/image_resize.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace gufo::core {
namespace {

template<class T>
struct FilterAxis {
  struct Range {
    unsigned first;
    std::size_t offset;
  };
  std::vector<Range> rows;
  std::vector<T> weights;
  unsigned precision{};
};

double Cubic(double x) {
  if (x < 1)
    return ((1.5 * x - 2.5) * x) * x + 1;
  if (x < 2)
    return ((-0.5 * x + 2.5) * x - 4) * x + 2;
  return 0;
}

template<bool CubicFilter>
auto MakeAxis(unsigned input, unsigned output) {
  using Real = std::conditional_t<CubicFilter, double, float>;
  using Weight = std::conditional_t<CubicFilter, std::int16_t, float>;
  FilterAxis<Weight> axis;
  std::vector<Real> normalized;
  const Real scale = Real(input) / Real(output);
  const Real stretch = std::max(Real(1), scale);
  const Real radius = stretch * (CubicFilter ? 2 : 1);
  Real maximum{};
  axis.rows.reserve(std::size_t(output) + 1);
  for (unsigned i = 0; i < output; ++i) {
    const Real center = (Real(i) + Real(0.5)) * scale;
    const unsigned first = static_cast<unsigned>(std::clamp(
        double(center - radius + Real(0.5)), 0.0, double(input - 1)));
    const unsigned end = static_cast<unsigned>(
        std::min(double(input), double(center + radius + Real(0.5))));
    const auto start = normalized.size();
    axis.rows.push_back({first, start});
    Real sum{};
    for (unsigned j = first; j < end; ++j) {
      const Real x = std::abs((Real(j) + Real(0.5) - center) / stretch);
      const Real weight =
          CubicFilter ? Real(Cubic(x)) : std::max(Real(0), Real(1) - x);
      normalized.push_back(weight);
      sum += weight;
    }
    if (!sum) {
      normalized.resize(start);
      normalized.push_back(1);
      axis.rows.back().first =
          static_cast<unsigned>(std::min(double(input - 1), double(center)));
      sum = 1;
    }
    for (auto n = start; n < normalized.size(); ++n) {
      normalized[n] /= sum;
      maximum = std::max(maximum, normalized[n]);
    }
  }
  axis.rows.push_back({0, normalized.size()});
  if constexpr (CubicFilter) {
    while (axis.precision < 22 &&
           int(0.5 + maximum * (1U << (axis.precision + 1))) < (1 << 15))
      ++axis.precision;
    axis.weights.reserve(normalized.size());
    for (const double w : normalized)
      axis.weights.push_back(
          static_cast<Weight>(std::round(w * (1U << axis.precision))));
  } else {
    axis.weights = std::move(normalized);
  }
  return axis;
}

template<bool Horizontal, class Weight, class In, class Out>
void ApplyAxis(const FilterAxis<Weight>& axis, const In* input, unsigned pitch,
               unsigned width, unsigned height, Out* output) {
  constexpr bool fixed = std::is_integral_v<Weight>;
  using Sum = std::conditional_t<fixed, std::int64_t, float>;
  const auto stride = Horizontal ? 3 : std::size_t(pitch) * 3;
  for (unsigned y = 0; y < height; ++y) {
    for (unsigned x = 0; x < width; ++x) {
      const auto row = Horizontal ? x : y;
      const auto range = axis.rows[row];
      const auto start = Horizontal ? std::size_t(y) * pitch + range.first
                                    : std::size_t(range.first) * pitch + x;
      for (unsigned c = 0; c < 3; ++c) {
        Sum value{};
        if constexpr (fixed)
          value = std::int64_t{1} << (axis.precision - 1);
        auto i = 3 * start + c;
        for (auto j = range.offset; j < axis.rows[row + 1].offset;
             ++j, i += stride)
          value += Sum(axis.weights[j]) * input[i];
        if constexpr (fixed)
          value = std::clamp<Sum>(value >> axis.precision, 0, 255);
        else if constexpr (!Horizontal)
          value = std::clamp(std::round(value), 0.0F, 255.0F);
        output[(std::size_t(y) * width + x) * 3 + c] = static_cast<Out>(value);
      }
    }
  }
}

std::size_t RgbSize(unsigned width, unsigned height) {
  if (!width || !height ||
      std::size_t(width) > std::numeric_limits<std::size_t>::max() / 3 / height)
    throw std::invalid_argument("invalid RGB resize dimensions");
  return std::size_t(width) * height * 3;
}
}  // namespace

std::vector<std::uint8_t> ResizeRgb(std::span<const std::uint8_t> rgb,
                                    unsigned width, unsigned height,
                                    unsigned out_width, unsigned out_height,
                                    ImageFilter filter) {
  if (rgb.size() != RgbSize(width, height))
    throw std::invalid_argument("incorrect source RGB size");
  if (width == out_width && height == out_height)
    return {rgb.begin(), rgb.end()};
  std::vector<std::uint8_t> output(RgbSize(out_width, out_height));
  auto resize = [&]<bool CubicFilter>() {
    using Intermediate = std::conditional_t<CubicFilter, std::uint8_t, float>;
    std::vector<Intermediate> horizontal(RgbSize(out_width, height));
    ApplyAxis<true>(MakeAxis<CubicFilter>(width, out_width), rgb.data(), width,
                    out_width, height, horizontal.data());
    ApplyAxis<false>(MakeAxis<CubicFilter>(height, out_height),
                     horizontal.data(), out_width, out_width, out_height,
                     output.data());
  };
  if (filter == ImageFilter::Triangle)
    resize.template operator()<false>();
  else
    resize.template operator()<true>();
  return output;
}

}  // namespace gufo::core
