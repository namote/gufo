#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>

namespace gufo::test {
// Block the F32 sum so long projection inputs retain the small squares.
inline float ProjectionInvRms(std::span<const float> row, float epsilon) {
  float energy = 0;
  for (std::size_t base = 0; base < row.size(); base += 64) {
    float partial = 0;
    for (float value :
         row.subspan(base, std::min<std::size_t>(64, row.size() - base)))
      partial = std::fma(value, value, partial);
    energy += partial;
  }
  return 1.0F / std::sqrt(energy / static_cast<float>(row.size()) + epsilon);
}

// F32 projection of the stored operands. Check both implementations at the
// first and last token and at two rotating channels of every intermediate row,
// and for every disagreement. The max error is reported relative to the sum of
// absolute products, which also gives a meaningful scale for nearly cancelling
// dots.
template<class Weight, class Input>
double CheckDenseProjection(std::span<const float> a, std::span<const float> b,
                            std::size_t rows, std::size_t k, Weight weight,
                            Input input, const char* name) {
  if (!rows || !k || a.empty() || a.size() != b.size() || a.size() % rows != 0)
    throw std::runtime_error(std::string(name) + " invalid output shape");
  double peak = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i]))
      throw std::runtime_error(std::string(name) + " nonfinite output");
    const auto t = i / rows, r = i % rows;
    if (a[i] == b[i] && a.size() > 4096 && t != 0 && t + 1 != a.size() / rows &&
        r != t % rows && r != rows - 1 - t % rows)
      continue;
    float ref = 0;
    double magnitude = 0;
    for (std::size_t j = 0; j < k; ++j) {
      const float x = input(t, j), w = weight(r, j);
      ref = std::fma(x, w, ref);
      magnitude += std::abs(double(x) * w);
    }
    const double error =
        std::max(std::abs(double(a[i]) - ref), std::abs(double(b[i]) - ref));
    if (!std::isfinite(ref) || !std::isfinite(magnitude) ||
        error > (1 + (k + 15) / 16) * 0x1p-23 * magnitude)
      throw std::runtime_error(std::string(name) +
                               " exceeds F32 dot bound at token " +
                               std::to_string(t) + " row " + std::to_string(r));
    if (magnitude)
      peak = std::max(peak, error / magnitude);
  }
  return peak;
}
}  // namespace gufo::test
