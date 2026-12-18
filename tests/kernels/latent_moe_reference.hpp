#pragma once

// Scalar oracles of the latent shortcut MoE (build/.../DEFINITION.md section
// e) and its MXFP4 experts (section i), written from the definition alone:
// no kernel or core decoder is included, so a shared misreading cannot hide.
// Routing works in F32 like the definition; projections accumulate in
// double.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace gufo::tests::latent_moe {

enum class Score { kSoftmax, kSigmoid };

struct Route {
  std::vector<int> ids;        // [tokens][k]
  std::vector<float> weights;  // [tokens][k]
};

/// p = softmax(logits) or sigmoid(logits); keys = p + bias (bias may be
/// empty); the k largest keys, ties to the lower expert;
/// weight = p / sum(chosen p) when renormalized, times scale.
inline Route RouteTokens(std::span<const float> logits, unsigned stride,
                         unsigned tokens, unsigned experts, unsigned k,
                         Score score, std::span<const float> bias,
                         bool renormalize, float scale) {
  Route out{std::vector<int>(std::size_t(tokens) * k),
            std::vector<float>(std::size_t(tokens) * k)};
  for (unsigned t = 0; t < tokens; ++t) {
    const float* row = logits.data() + std::size_t(t) * stride;
    std::vector<float> p(experts);
    if (score == Score::kSoftmax) {
      const float mx = *std::max_element(row, row + experts);
      double sum = 0;
      for (unsigned e = 0; e < experts; ++e)
        sum += p[e] = std::exp(row[e] - mx);
      for (auto& v : p)
        v = float(v / sum);
    } else {
      for (unsigned e = 0; e < experts; ++e)
        p[e] = 1.F / (1.F + std::exp(-row[e]));
    }
    std::vector<unsigned> order(experts);
    std::iota(order.begin(), order.end(), 0U);
    const auto key = [&](unsigned e) {
      // A NaN key ranks last, keeping the sort a strict weak order.
      const float v = bias.empty() ? p[e] : p[e] + bias[e];
      return std::isnan(v) ? -std::numeric_limits<float>::infinity() : v;
    };
    std::stable_sort(order.begin(), order.end(),
                     [&](unsigned a, unsigned b) { return key(a) > key(b); });
    float sum = 0;
    for (unsigned s = 0; s < k; ++s)
      sum += p[order[s]];
    for (unsigned s = 0; s < k; ++s) {
      out.ids[t * k + s] = int(order[s]);
      const float w = renormalize ? p[order[s]] / sum : p[order[s]];
      out.weights[t * k + s] = w * scale;
    }
  }
  return out;
}

/// act(x) = (max(0, c * tanh(x / c)))^2.
inline double ClampedReluSquared(double x, double c) {
  const double t = std::max(0.0, c * std::tanh(x / c));
  return t * t;
}

/// e2m1 code (bit 3 sign) per the OCP MX specification.
inline double E2m1(unsigned code) {
  static constexpr double magnitude[8]{0, 0.5, 1, 1.5, 2, 3, 4, 6};
  return (code & 8 ? -1 : 1) * magnitude[code & 7];
}

/// Stored MXFP4 rows ([rows][cols/2] code bytes, [rows][cols/32] E8M0
/// scales) to doubles. `low_even`: the low nibble holds the even element.
inline std::vector<double> DecodeMxfp4(std::span<const std::uint8_t> codes,
                                       std::span<const std::uint8_t> scales,
                                       std::size_t rows, std::size_t cols,
                                       bool low_even) {
  if (cols % 32 || codes.size() < rows * cols / 2 ||
      scales.size() < rows * cols / 32)
    throw std::invalid_argument("MXFP4 oracle shape");
  std::vector<double> out(rows * cols);
  for (std::size_t r = 0; r < rows; ++r)
    for (std::size_t block = 0; block < cols / 32; ++block) {
      const unsigned s = scales[r * cols / 32 + block];
      const double scale =
          s == 255 ? std::nan("") : std::ldexp(1.0, int(s) - 127);
      for (std::size_t i = block * 32; i < block * 32 + 32; ++i) {
        const unsigned byte = codes[r * cols / 2 + i / 2];
        const unsigned lo = byte & 15, hi = byte >> 4;
        const unsigned code = (i % 2 == 0) == low_even ? lo : hi;
        out[r * cols + i] = E2m1(code) * scale;
      }
    }
  return out;
}

/// y[r] = sum_i w[r][i] x[i] over a [rows][cols] matrix.
inline std::vector<double> Project(std::span<const double> w,
                                   std::span<const double> x, std::size_t rows,
                                   std::size_t cols) {
  std::vector<double> y(rows);
  for (std::size_t r = 0; r < rows; ++r) {
    double sum = 0;
    for (std::size_t i = 0; i < cols; ++i)
      sum += w[r * cols + i] * x[i];
    y[r] = sum;
  }
  return y;
}

inline std::vector<double> RmsNorm(std::span<const double> x,
                                   std::span<const double> gamma,
                                   double eps = 1e-5) {
  double ss = 0;
  for (double v : x)
    ss += v * v;
  const double inv = 1 / std::sqrt(ss / double(x.size()) + eps);
  std::vector<double> y(x.size());
  for (std::size_t i = 0; i < x.size(); ++i)
    y[i] = x[i] * inv * gamma[i];
  return y;
}

/// One expert (or the shared expert): w2 act(w1 x).
inline std::vector<double> UngatedMlp(std::span<const double> w1,
                                      std::span<const double> w2,
                                      std::span<const double> x,
                                      std::size_t hidden, double clamp) {
  auto h = Project(w1, x, hidden, x.size());
  for (auto& v : h)
    v = ClampedReluSquared(v, clamp);
  return Project(w2, h, w2.size() / hidden, hidden);
}

/// One token of the latent shortcut MoE with its routing already chosen:
/// z = down x_sc; r = sum_i weight_i E_i(z); routed = up RMSNorm(r);
/// u = routed + shared(x_ffn). `experts_w1/w2[e]` are decoded experts.
struct LatentWeights {
  std::span<const double> down, norm, up, shared_w1, shared_w2;
  std::span<const std::vector<double>> w1, w2;
  std::size_t hidden, latent, expert_hidden, shared_hidden;
  double clamp;
};
inline std::vector<double> LatentMoe(const LatentWeights& m,
                                     std::span<const double> x_sc,
                                     std::span<const double> x_ffn,
                                     std::span<const int> ids,
                                     std::span<const float> weights) {
  const auto z = Project(m.down, x_sc, m.latent, m.hidden);
  std::vector<double> r(m.latent);
  for (std::size_t s = 0; s < ids.size(); ++s) {
    const auto e =
        UngatedMlp(m.w1[ids[s]], m.w2[ids[s]], z, m.expert_hidden, m.clamp);
    for (std::size_t i = 0; i < m.latent; ++i)
      r[i] += weights[s] * e[i];
  }
  auto u = Project(m.up, RmsNorm(r, m.norm), m.hidden, m.latent);
  const auto shared =
      UngatedMlp(m.shared_w1, m.shared_w2, x_ffn, m.shared_hidden, m.clamp);
  for (std::size_t i = 0; i < m.hidden; ++i)
    u[i] += shared[i];
  return u;
}

/// sqrt(sum (a - b)^2 / sum b^2), throwing over `limit` or on a NaN.
template<class A, class B>
double RelativeL2(std::span<const A> actual, std::span<const B> expected,
                  const std::string& what, double limit) {
  if (actual.size() != expected.size())
    throw std::runtime_error(what + ": size mismatch");
  double error = 0, energy = 0;
  for (std::size_t i = 0; i < actual.size(); ++i) {
    const double d = double(actual[i]) - double(expected[i]);
    error += d * d;
    energy += double(expected[i]) * double(expected[i]);
  }
  const double rel = std::sqrt(error / std::max(energy, 1e-300));
  if (!(rel <= limit))
    throw std::runtime_error(what + ": relative L2 " + std::to_string(rel));
  return rel;
}

}  // namespace gufo::tests::latent_moe
