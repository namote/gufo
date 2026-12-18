#include "src/models/mistral5/reference_ops.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <thread>

#include "src/core/cpu_ops.hpp"
#include "src/core/quant/host_convert.hpp"

namespace gufo::models::mistral5::cpu {
namespace {

using core::cpu::Sigmoid;

const std::array<float, 256>& E4m3Values() {
  static const auto table = [] {
    std::array<float, 256> t{};
    for (unsigned b = 0; b < 256; ++b)
      t[b] = quant::E4m3ToFloat(static_cast<std::uint8_t>(b));
    return t;
  }();
  return table;
}

}  // namespace

void DecodeMxfp4Row(const std::uint8_t* packed, const std::uint8_t* scales,
                    std::size_t cols, NibbleOrder order, float* out) {
  const unsigned even_shift = order == NibbleOrder::kLowFirst ? 0U : 4U;
  for (std::size_t i = 0; i < cols; i += 2) {
    const std::uint8_t byte = packed[i / 2];
    const float scale = quant::E8m0ToFloat(scales[i / 32]);
    out[i] = quant::E2m1ToFloat((byte >> even_shift) & 0xFU) * scale;
    out[i + 1] = quant::E2m1ToFloat((byte >> (4U - even_shift)) & 0xFU) * scale;
  }
}

float RoundE4m3(float x) noexcept {
  return E4m3Values()[quant::FloatToE4m3SatRne(x)];
}

void QuantizeMxfp8Weights(std::span<float> row, const float* qscale,
                          std::size_t block) {
  for (std::size_t i = 0; i < row.size(); ++i) {
    const float s = qscale[i / block];
    row[i] = RoundE4m3(row[i] / s) * s;
  }
}

void QuantizeMxfp8Activations(std::span<float> x, std::size_t block) {
  for (std::size_t begin = 0; begin < x.size(); begin += block) {
    const auto values = x.subspan(begin, std::min(block, x.size() - begin));
    float amax = 0.0F;
    for (const float v : values)
      amax = std::max(amax, std::fabs(v));
    if (amax == 0.0F)
      continue;
    // s = 2^ceil(log2(amax / 448)); frexp gives amax / 448 = m 2^e, m in
    // [0.5, 1), so the ceiling is e, or e - 1 when m is exactly 0.5.
    int e = 0;
    const double m = std::frexp(static_cast<double>(amax) / 448.0, &e);
    const float s = std::ldexp(1.0F, m == 0.5 ? e - 1 : e);
    for (float& v : values)
      v = RoundE4m3(v / s) * s;
  }
}

float ClampedSquaredRelu(float x, float clamp) noexcept {
  const float y = std::max(0.0F, clamp * std::tanh(x / clamp));
  return y * y;
}

void WideRead(std::span<const float> streams, std::span<const float> logits,
              std::span<float> out) {
  const std::size_t dim = out.size();
  std::fill(out.begin(), out.end(), 0.0F);
  for (std::size_t s = 0; s < logits.size(); ++s) {
    const float a = Sigmoid(logits[s]);
    for (std::size_t i = 0; i < dim; ++i)
      out[i] += a * streams[s * dim + i];
  }
}

void WideWrite(std::span<float> streams, std::span<const float> write,
               std::span<const float> retention, float max_forget,
               std::span<const float> u) {
  const std::size_t dim = u.size();
  for (std::size_t s = 0; s < write.size(); ++s) {
    const float keep = 1.0F - max_forget * Sigmoid(-retention[s]);
    const float gain = 2.0F * Sigmoid(write[s]);
    for (std::size_t i = 0; i < dim; ++i)
      streams[s * dim + i] = streams[s * dim + i] * keep + gain * u[i];
  }
}

void RoundBf16(std::span<float> x) {
  for (float& v : x)
    v = quant::Bf16ToFloat(quant::FloatToBf16Rne(v));
}

Route SigmoidRoute(std::span<const float> logits, std::span<const float> bias,
                   std::uint32_t k, float scale) {
  if (k > logits.size() || bias.size() != logits.size())
    throw std::invalid_argument("router: k or bias size out of range");
  std::vector<float> p(logits.size()), choice(logits.size());
  for (std::size_t e = 0; e < logits.size(); ++e) {
    p[e] = Sigmoid(logits[e]);
    choice[e] = p[e] + bias[e];
  }
  Route route;
  route.experts = TopK(choice, k);
  double sum = 0.0;
  for (const auto e : route.experts)
    sum += p[e];
  for (const auto e : route.experts)
    route.weights.push_back(static_cast<float>(p[e] / sum) * scale);
  return route;
}

std::vector<std::uint32_t> TopK(std::span<const float> scores,
                                std::uint32_t k) {
  std::vector<std::uint32_t> order(scores.size());
  std::iota(order.begin(), order.end(), 0U);
  if (order.size() <= k)
    return order;
  std::partial_sort(order.begin(), order.begin() + k, order.end(),
                    [&](std::uint32_t a, std::uint32_t b) {
                      return scores[a] > scores[b] ||
                             (scores[a] == scores[b] && a < b);
                    });
  order.resize(k);
  std::sort(order.begin(), order.end());
  return order;
}

void GdpStep(std::span<float> state, std::span<const float> q,
             std::span<const float> k, std::span<const float> v,
             std::span<const float> beta, float g, std::span<float> out) {
  const std::size_t dk = q.size(), dv = out.size(), n = beta.size();
  const float decay = std::exp(g);
  for (float& s : state)
    s *= decay;
  for (std::size_t j = 0; j < n; ++j) {
    const float* kj = k.data() + j * dk;
    const float* vj = v.data() + j * dv;
    for (std::size_t r = 0; r < dv; ++r) {
      float* row = state.data() + r * dk;
      double sk = 0.0;
      for (std::size_t c = 0; c < dk; ++c)
        sk += static_cast<double>(row[c]) * kj[c];
      const float delta = beta[j] * (vj[r] - static_cast<float>(sk));
      for (std::size_t c = 0; c < dk; ++c)
        row[c] += delta * kj[c];
    }
  }
  const float scale = 1.0F / std::sqrt(static_cast<float>(dk));
  for (std::size_t r = 0; r < dv; ++r) {
    const float* row = state.data() + r * dk;
    double acc = 0.0;
    for (std::size_t c = 0; c < dk; ++c)
      acc += static_cast<double>(row[c]) * q[c];
    out[r] = static_cast<float>(acc) * scale;
  }
}

float IndexerScore(std::span<const float> q, std::span<const float> weights,
                   std::span<const float> key) {
  const std::size_t dim = key.size();
  double score = 0.0;
  for (std::size_t h = 0; h < weights.size(); ++h) {
    double dot = 0.0;
    for (std::size_t i = 0; i < dim; ++i)
      dot += static_cast<double>(q[h * dim + i]) * key[i];
    score += weights[h] * std::max(0.0, dot);
  }
  return static_cast<float>(score);
}

void ParallelFor(std::size_t count, unsigned threads,
                 const std::function<void(std::size_t, std::size_t)>& fn) {
  const std::size_t workers =
      std::min<std::size_t>(std::max(1U, threads), count);
  if (workers <= 1) {
    if (count)
      fn(0, count);
    return;
  }
  std::vector<std::jthread> pool;
  pool.reserve(workers - 1);
  const std::size_t chunk = (count + workers - 1) / workers;
  for (std::size_t w = 1; w < workers; ++w) {
    const std::size_t begin = w * chunk, end = std::min(count, begin + chunk);
    if (begin < end)
      pool.emplace_back([&fn, begin, end] { fn(begin, end); });
  }
  fn(0, std::min(count, chunk));
}

}  // namespace gufo::models::mistral5::cpu
