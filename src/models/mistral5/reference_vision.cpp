// Scalar vision oracle. Pixels, patch filters and encoder weights are read
// directly in their specified order; no runtime tiles or device layouts.
#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "src/core/cpu_ops.hpp"
#include "src/models/mistral5/image.hpp"
#include "src/models/mistral5/reference.hpp"

namespace gufo::models::mistral5 {

std::vector<float> Reference::EncodeImage(const ImagePixels& input) {
  if (!w_.vision || !c_.vision)
    throw std::invalid_argument("reference: no vision encoder");
  const auto& cfg = *c_.vision;
  const auto& weights = *w_.vision;
  const auto grid = input.grid;
  const std::size_t p = cfg.patch, m = cfg.merge, h = cfg.hidden;
  const auto cols = grid.cols * m, rows = grid.rows * m, n = cols * rows;
  if (!n || input.rgb.size() != n * 3 * p * p)
    throw std::invalid_argument("reference: inconsistent image grid");
  using Row = std::vector<float>;
  Row patch(3 * p * p);
  std::vector<Row> x(n, Row(h));
  for (std::size_t t = 0; t < n; ++t) {
    for (std::size_t c = 0; c < 3; ++c)
      for (std::size_t i = 0; i < p; ++i)
        for (std::size_t j = 0; j < p; ++j) {
          const auto y = (t / cols) * p + i;
          const auto u = (t % cols) * p + j;
          patch[(c * p + i) * p + j] = input.rgb[(y * cols * p + u) * 3 + c];
        }
    MatVec(weights.patch, patch, x[t]);
    core::cpu::RmsNorm(x[t], weights.pre_norm.data(), 1e-5F);
  }

  const auto dim = h / cfg.heads;
  const auto rotate = [&](Row& row, std::size_t t) {
    for (std::size_t head = 0; head < h; head += dim) {
      for (std::size_t pair = 0; pair < dim / 2; ++pair) {
        const bool horizontal = pair >= dim / 4;
        const auto position = horizontal ? t % cols : t / cols;
        const auto freq = 2 * (pair % (dim / 4)) + horizontal;
        const double angle =
            position * std::pow(cfg.rope_theta, -2.0 * freq / dim);
        const auto i = head + 2 * pair;
        const auto a = row[i], b = row[i + 1];
        row[i] = static_cast<float>(a * std::cos(angle) - b * std::sin(angle));
        row[i + 1] =
            static_cast<float>(a * std::sin(angle) + b * std::cos(angle));
      }
    }
  };
  std::vector<Row> q(n, Row(h)), k(n, Row(h)), v(n, Row(h));
  Row context(h), update(h), gate(cfg.intermediate), up(cfg.intermediate);
  std::vector<double> scores(n);
  for (const auto& layer : weights.layers) {
    for (std::size_t t = 0; t < n; ++t) {
      auto z = x[t];
      core::cpu::RmsNorm(z, layer.attention_norm.data(), 1e-5F);
      MatVec(layer.q, z, q[t]);
      MatVec(layer.k, z, k[t]);
      MatVec(layer.v, z, v[t]);
      rotate(q[t], t);
      rotate(k[t], t);
    }
    // Bidirectional softmax over all patches of this image.
    for (std::size_t t = 0; t < n; ++t) {
      for (std::size_t head = 0; head < h; head += dim) {
        for (std::size_t j = 0; j < n; ++j) {
          double dot = 0;
          for (std::size_t i = head; i < head + dim; ++i)
            dot += double(q[t][i]) * k[j][i];
          scores[j] = dot / std::sqrt(double(dim));
        }
        const double maximum = *std::max_element(scores.begin(), scores.end());
        double sum = 0;
        for (auto& score : scores) {
          score = std::exp(score - maximum);
          sum += score;
        }
        for (std::size_t i = head; i < head + dim; ++i) {
          double value = 0;
          for (std::size_t j = 0; j < n; ++j)
            value += v[j][i] * scores[j];
          context[i] = static_cast<float>(value / sum);
        }
      }
      MatVec(layer.out, context, update);
      for (std::size_t i = 0; i < h; ++i)
        x[t][i] += update[i];
      auto z = x[t];
      core::cpu::RmsNorm(z, layer.ffn_norm.data(), 1e-5F);
      MatVec(layer.gate, z, gate);
      MatVec(layer.up, z, up);
      for (std::size_t i = 0; i < gate.size(); ++i)
        gate[i] = core::cpu::Silu(gate[i]) * up[i];
      MatVec(layer.down, gate, update);
      for (std::size_t i = 0; i < h; ++i)
        x[t][i] += update[i];
    }
  }
  for (auto& row : x)
    core::cpu::RmsNorm(row, weights.merge_norm.data(), 1e-5F);
  Row merged(h * m * m), adapted(c_.hidden), out(grid.Features() * c_.hidden);
  for (std::size_t t = 0; t < grid.Features(); ++t) {
    for (std::size_t c = 0; c < h; ++c)
      for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < m; ++j) {
          const auto y = (t / grid.cols) * m + i;
          const auto u = (t % grid.cols) * m + j;
          merged[(c * m + i) * m + j] = x[y * cols + u][c];
        }
    MatVec(weights.merge, merged, update);
    MatVec(weights.adapter_in, update, adapted);
    for (auto& z : adapted)
      z *= 0.5F * (1.F + std::tanh(0.7978845608028654F * z *
                                   (1.F + 0.044715F * z * z)));
    MatVec(weights.adapter_out, adapted,
           std::span(out).subspan(t * c_.hidden, c_.hidden));
  }
  return out;
}

}  // namespace gufo::models::mistral5
