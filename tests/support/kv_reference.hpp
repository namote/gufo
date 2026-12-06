#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include "tests/support/kvarn_fake_quant.hpp"

namespace gufo::testing::kv {

inline bool Within(float actual, float expected, float bound) {
  return std::isfinite(actual) && std::isfinite(expected) &&
         std::abs(actual - expected) <= bound;
}

// The conversion to FP16 is allowed one storage step, including subnormals.
inline float HalfStep(float x) {
  return std::max(0x1p-24F, 0x1p-10F * std::abs(x));
}

struct NormRope {
  std::vector<float> value, bound;

  NormRope(std::span<const float> input, std::span<const float> weight,
           unsigned heads, unsigned start, unsigned rotary, float theta,
           float rms_epsilon = 1e-6F)
      : value(input.begin(), input.end()), bound(value.size(), 0) {
    const unsigned dim = weight.size();
    constexpr float epsilon = std::numeric_limits<float>::epsilon();
    for (std::size_t h = 0; heads && h < value.size() / dim; ++h) {
      auto head = std::span(value).subspan(h * dim, dim);
      float squares = 0;
      for (float x : head)
        squares += x * x;
      const float inv = 1.F / std::sqrt(squares / dim + rms_epsilon);
      for (unsigned d = 0; d < dim; ++d) {
        head[d] = (head[d] * inv) * weight[d];
        bound[h * dim + d] = 32 * epsilon * (1.F + std::abs(head[d]));
      }
      for (unsigned j = 0; j < rotary / 2; ++j) {
        const float frequency = std::pow(theta, -2.F * j / rotary);
        const float angle = (start + h / heads) * frequency;
        const float a = head[j], b = head[j + rotary / 2];
        head[j] = a * std::cos(angle) - b * std::sin(angle);
        head[j + rotary / 2] = a * std::sin(angle) + b * std::cos(angle);
        const float norm = std::hypot(a, b);
        bound[h * dim + j] = bound[h * dim + j + rotary / 2] =
            (1.F + norm) * 32 * epsilon +
            (j ? norm * 4 * epsilon * angle : 0.F);
      }
    }
  }
  void Check(std::span<const float> observed) const {
    if (observed.size() != value.size())
      throw std::runtime_error("wrong RMS/RoPE extent");
    for (std::size_t i = 0; i < value.size(); ++i)
      if (!Within(observed[i], value[i], bound[i]))
        throw std::runtime_error("prepared head differs from F32 RMS/RoPE");
  }
};

inline float TileValue(const kvarn::QuantizedTile& tile, unsigned r,
                       unsigned c) {
  return (tile.codes[r * tile.column.size() + c] *
              kvarn::HalfToFloat(tile.scale[r]) +
          kvarn::HalfToFloat(tile.zero[r])) *
         kvarn::HalfToFloat(tile.column[c]);
}

template<class Actual>
double TileError(const kvarn::QuantizedTile& expected, Actual actual) {
  double squared = 0, reference = 0;
  for (unsigned r = 0; r < expected.scale.size(); ++r)
    for (unsigned c = 0; c < expected.column.size(); ++c) {
      const float x = TileValue(expected, r, c), y = actual(r, c);
      if (!std::isfinite(x) || !std::isfinite(y))
        return std::numeric_limits<double>::infinity();
      const double d = double(x) - y;
      squared += d * d;
      reference += double(x) * x;
    }
  return std::sqrt(squared / std::max(reference, 1e-30));
}
}  // namespace gufo::testing::kv
