#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gufo::testing::recurrent {

struct Heads {
  unsigned keys, values, key_dim, value_dim;
};

// One scalar F32 step. State is S[value head, value, key]. First decay S,
// then correct its prediction along the normalized key, then read with Q.
inline void DeltaRow(Heads g, std::span<const float> qkv,
                     std::span<const float> alpha, std::span<const float> beta,
                     std::span<const float> a, std::span<const float> dt,
                     std::span<float> state, std::span<float> output,
                     bool normalize = true, std::span<const float> norm = {},
                     std::span<const float> gate = {}) {
  const auto square_sum = [](auto x) {
    return std::inner_product(x.begin(), x.end(), x.begin(), 0.F);
  };
  const auto key_size = g.keys * g.key_dim;
  for (unsigned h = 0; h < g.values; ++h) {
    const auto offset = (h % g.keys) * g.key_dim;
    const auto q = qkv.subspan(offset, g.key_dim);
    const auto k = qkv.subspan(key_size + offset, g.key_dim);
    const auto v = qkv.subspan(2 * key_size + h * g.value_dim, g.value_dim);
    const float kn = 1.F / std::sqrt(square_sum(k) + 1e-6F);
    const float qn = 1.F / std::sqrt((square_sum(q) + 1e-6F) * g.key_dim);
    const float x = alpha[h] + dt[h];
    const float decay = std::exp(
        a[h] * (std::max(x, 0.F) + std::log1p(std::exp(-std::abs(x)))));
    const float gain = 1.F / (1.F + std::exp(-beta[h]));
    auto out = output.subspan(h * g.value_dim, g.value_dim);
    for (unsigned j = 0; j < g.value_dim; ++j) {
      auto s = state.subspan((h * g.value_dim + j) * g.key_dim, g.key_dim);
      float prediction = 0;
      for (unsigned i = 0; i < g.key_dim; ++i) {
        s[i] *= decay;
        prediction += s[i] * (k[i] * kn);
      }
      const float correction = gain * (v[j] - prediction);
      float y = 0;
      for (unsigned i = 0; i < g.key_dim; ++i) {
        s[i] += correction * (k[i] * kn);
        y += s[i] * (q[i] * qn);
      }
      out[j] = y;
    }
    if (normalize) {
      const float rms = std::sqrt(square_sum(out) / g.value_dim + 1e-6F);
      for (unsigned j = 0; j < g.value_dim; ++j) {
        out[j] = out[j] / rms * (norm.empty() ? 1.F : norm[j]);
        if (!gate.empty()) {
          const float z = gate[h * g.value_dim + j];
          out[j] *= z / (1.F + std::exp(-z));
        }
      }
    }
  }
}

inline void Convolve(std::span<const float> x, std::span<const float> weights,
                     std::span<float> history, std::span<float> out) {
  const auto taps = weights.size() / x.size();
  for (std::size_t c = 0; c < x.size(); ++c) {
    auto h = history.subspan(c * taps, taps);
    std::move(h.begin() + 1, h.end(), h.begin());
    h.back() = x[c];
    const float y =
        std::inner_product(h.begin(), h.end(), weights.begin() + c * taps, 0.F);
    out[c] = y / (1.F + std::exp(-y));
  }
}

struct Batch {
  std::vector<float> history, state, out;
};
inline Batch ConvolvedDelta(
    Heads g, std::span<const float> input, std::span<const float> weights,
    std::span<const float> alpha, std::span<const float> beta,
    std::span<const float> decay, std::span<const float> dt,
    std::span<const float> norm, std::span<const float> gate,
    std::vector<float> history, std::vector<float> state) {
  const auto inner = g.values * g.value_dim,
             width = 2 * g.keys * g.key_dim + inner;
  const auto rows = input.size() / width;
  std::vector<float> c(width), out(rows * inner);
  for (std::size_t t = 0; t < rows; ++t) {
    Convolve(input.subspan(t * width, width), weights, history, c);
    DeltaRow(g, c, alpha.subspan(t * g.values, g.values),
             beta.subspan(t * g.values, g.values), decay, dt, state,
             std::span(out).subspan(t * inner, inner), true, norm,
             gate.subspan(t * inner, inner));
  }
  return {std::move(history), std::move(state), std::move(out)};
}
inline double Error(std::span<const float> expected,
                    std::span<const float> actual, double limit,
                    const char* what) {
  if (expected.size() != actual.size())
    throw std::runtime_error(std::string(what) + " extent");
  double diff = 0, energy = 0;
  for (std::size_t i = 0; i < actual.size(); ++i) {
    const double delta = double(actual[i]) - expected[i];
    diff += delta * delta;
    energy += double(expected[i]) * expected[i];
  }
  const double rel = diff == 0 ? 0 : std::sqrt(diff / energy);
  if (!(rel <= limit))
    throw std::runtime_error(std::string(what) + " relative L2 " +
                             std::to_string(rel));
  return rel;
}

}  // namespace gufo::testing::recurrent
