#pragma once
// Scalar oracle of indexer-selected (sparse) attention, written from its
// definition. It shares no code with the kernels: the GPU operator tests
// compare against it.
//
// Attention (GQA; one KV head is MQA), per query position t and head h with
// KV head h / (heads / kv_heads):
//   o_h(t) = sum_{s in T(t)} softmax_s(scale * q_h(t) . k_s) v_s,
// no rotary, no gate. T(t) is every causal position [0, t] for dense
// attention, else the indexer's selection.
// Indexer (per token, ratio 1): qI_h(t) and kI_s rows, per-query head
// weights w_h(t) (1 when absent),
//   score(t, s) = sum_h w_h(t) ReLU(qI_h(t) . kI_s),
//   T(t) = the top_k highest scores among s <= t; all of [0, t] when
//   t + 1 <= top_k. Equal scores keep the lower position.
// Block selection (ratio r > 1, Qwen's pooled keys) scores complete blocks
// b < (t + 1) / r the same way and keeps the top `budget` blocks plus the
// incomplete tail [(t + 1) / r * r, t]; every block when they fit.
// Key normalization at store time: LayerNorm with weight and bias,
//   y = (x - mean) / sqrt(var + eps) * w + b, var the biased variance.
// Arithmetic is double; inputs and outputs are float.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace gufo::tests::sparse_attention {

inline std::vector<float> LayerNorm(std::span<const float> x,
                                    std::span<const float> w,
                                    std::span<const float> b, double eps) {
  if (w.size() != x.size() || b.size() != x.size())
    throw std::invalid_argument("LayerNorm parameter width");
  double mean = 0;
  for (float v : x)
    mean += v;
  mean /= double(x.size());
  double var = 0;
  for (float v : x)
    var += (v - mean) * (v - mean);
  var /= double(x.size());
  const double inv = 1.0 / std::sqrt(var + eps);
  std::vector<float> y(x.size());
  for (std::size_t i = 0; i < x.size(); ++i)
    y[i] = float((x[i] - mean) * inv * w[i] + b[i]);
  return y;
}

/// sum_h w_h ReLU(q_h . k): q [heads][dim], k [dim], w [heads] or null.
inline double IndexScore(const float* q, const float* w, const float* k,
                         std::uint32_t heads, std::uint32_t dim) {
  double total = 0;
  for (std::uint32_t h = 0; h < heads; ++h) {
    double dot = 0;
    for (std::uint32_t i = 0; i < dim; ++i)
      dot += double(q[std::size_t{h} * dim + i]) * k[i];
    total += (w ? double(w[h]) : 1.0) * std::max(dot, 0.0);
  }
  return total;
}

/// The `k` highest of scores[0, n), equal scores ranked by lower index;
/// every index when n <= k. Ascending indices.
inline std::vector<std::uint32_t> TopK(std::span<const double> scores,
                                       std::uint32_t k) {
  std::vector<std::uint32_t> order(scores.size());
  std::iota(order.begin(), order.end(), 0U);
  if (order.size() > k) {
    std::stable_sort(order.begin(), order.end(),
                     [&](std::uint32_t a, std::uint32_t b) {
                       return scores[a] > scores[b];
                     });
    order.resize(k);
    std::sort(order.begin(), order.end());
  }
  return order;
}

/// Visible key positions of query position `t` under a block selection of
/// ratio `ratio` (1: single tokens) from the selected block indices.
inline std::vector<std::uint32_t> Positions(
    std::span<const std::uint32_t> blocks, std::uint32_t t,
    std::uint32_t ratio) {
  std::vector<std::uint32_t> out;
  for (std::uint32_t b : blocks)
    for (std::uint32_t r = 0; r < ratio; ++r)
      out.push_back(b * ratio + r);
  for (std::uint32_t s = (t + 1) / ratio * ratio; s <= t; ++s)
    out.push_back(s);
  return out;
}

struct Heads {
  std::uint32_t heads, kv_heads, dim;
  double scale;
};

/// One query row's attention over `positions`: q [heads][dim], K and V rows
/// [s][kv_heads][dim], out [heads][dim].
inline void Attend(const Heads& g, const float* q, const float* k,
                   const float* v, std::span<const std::uint32_t> positions,
                   float* out) {
  const std::uint32_t group = g.heads / g.kv_heads;
  const std::size_t row = std::size_t{g.kv_heads} * g.dim;
  std::vector<double> logits(positions.size()), acc(g.dim);
  for (std::uint32_t h = 0; h < g.heads; ++h) {
    const std::size_t kv = std::size_t{h / group} * g.dim;
    double peak = -INFINITY;
    for (std::size_t j = 0; j < positions.size(); ++j) {
      double dot = 0;
      for (std::uint32_t i = 0; i < g.dim; ++i)
        dot += double(q[std::size_t{h} * g.dim + i]) *
               k[positions[j] * row + kv + i];
      logits[j] = dot * g.scale;
      peak = std::max(peak, logits[j]);
    }
    double sum = 0;
    std::fill(acc.begin(), acc.end(), 0.0);
    for (std::size_t j = 0; j < positions.size(); ++j) {
      const double p = std::exp(logits[j] - peak);
      sum += p;
      for (std::uint32_t i = 0; i < g.dim; ++i)
        acc[i] += p * v[positions[j] * row + kv + i];
    }
    for (std::uint32_t i = 0; i < g.dim; ++i)
      out[std::size_t{h} * g.dim + i] = sum > 0 ? float(acc[i] / sum) : 0.F;
  }
}

/// Whether a device selection `got` (ascending indices) agrees with the
/// oracle's top-k over `scores` up to near ties: the same count, and every
/// index in only one of the two sets scores within `tolerance` (relative,
/// denominator at least one) of the oracle's lowest kept score.
inline bool SelectionAgrees(std::span<const double> scores,
                            std::span<const std::uint32_t> want,
                            std::span<const std::uint32_t> got,
                            double tolerance) {
  if (want.size() != got.size())
    return false;
  double threshold = INFINITY;
  for (std::uint32_t i : want)
    threshold = std::min(threshold, scores[i]);
  const double bound = tolerance * std::max(1.0, std::abs(threshold));
  std::vector<std::uint32_t> only;
  std::set_symmetric_difference(want.begin(), want.end(), got.begin(),
                                got.end(), std::back_inserter(only));
  return std::ranges::all_of(only, [&](std::uint32_t i) {
    return i < scores.size() && std::abs(scores[i] - threshold) <= bound;
  });
}

}  // namespace gufo::tests::sparse_attention
