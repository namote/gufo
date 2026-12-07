#ifndef GUFO_TESTS_MODELS_QWEN4EXP_DFLASH_REFERENCE_HPP_
#define GUFO_TESTS_MODELS_QWEN4EXP_DFLASH_REFERENCE_HPP_

// Scalar F32 reference of the DFlash-2 drafter forward (independent of the
// HIP executor): context injection and one block up to the selector, from
// host weights (QwenDFlashWeights::LoadFromSafetensors or LoadFromGguf).
// Equations: z-lab/dflash model_mlx.py and the SGLang DFlash2DraftModel
// (grouped dynamic convolution around attention and MLP, Qwen3 RMSNorm,
// neox rotary, sliding window, causal or bidirectional block attention).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

#include "src/families/qwen/dflash/weights.hpp"

namespace gufo::test::dflash {

using Weights = speculative::QwenDFlashWeights;

/// y[r][o] = W[o] . x[r], W row-major [out][in] (any TensorRef::Get type).
inline std::vector<float> MatMul(const core::weights::TensorRef& w,
                                 std::size_t out, std::size_t in,
                                 std::span<const float> x, std::size_t rows) {
  if (w.num_elements != out * in || x.size() < rows * in)
    throw std::invalid_argument("reference matmul shape");
  std::vector<float> y(rows * out), row(in);
  for (std::size_t o = 0; o < out; ++o) {
    for (std::size_t i = 0; i < in; ++i)
      row[i] = w.Get(o * in + i);
    for (std::size_t r = 0; r < rows; ++r) {
      double sum = 0;
      const float* xr = x.data() + r * in;
      for (std::size_t i = 0; i < in; ++i)
        sum += static_cast<double>(row[i]) * xr[i];
      y[r * out + o] = static_cast<float>(sum);
    }
  }
  return y;
}

/// Qwen3 RMSNorm (x * w, eps 1e-6) over rows of `width`.
inline void RmsNorm(std::span<float> x, const core::weights::TensorRef& w,
                    std::size_t width) {
  for (std::size_t r = 0; r * width < x.size(); ++r) {
    float* v = x.data() + r * width;
    double square = 0;
    for (std::size_t i = 0; i < width; ++i)
      square += static_cast<double>(v[i]) * v[i];
    const double inverse = 1.0 / std::sqrt(square / width + 1e-6);
    for (std::size_t i = 0; i < width; ++i)
      v[i] = static_cast<float>(v[i] * inverse * w.Get(i));
  }
}

/// Per-head RMSNorm, then neox rotary over the first rotary_dim lanes.
inline void NormRope(std::span<float> x, const core::weights::TensorRef& norm,
                     std::size_t heads, std::size_t head_dim,
                     std::size_t rotary_dim, double theta,
                     std::uint32_t first_position, std::size_t rows) {
  for (std::size_t r = 0; r < rows; ++r) {
    const double position = first_position + r;
    for (std::size_t h = 0; h < heads; ++h) {
      auto head = x.subspan((r * heads + h) * head_dim, head_dim);
      RmsNorm(head, norm, head_dim);
      const std::size_t half = rotary_dim / 2;
      for (std::size_t i = 0; i < half; ++i) {
        const double frequency =
            std::pow(theta, -2.0 * static_cast<double>(i) / rotary_dim);
        const double angle = position * frequency;
        const double c = std::cos(angle), s = std::sin(angle);
        const double x0 = head[i], x1 = head[i + half];
        head[i] = static_cast<float>(x0 * c - x1 * s);
        head[i + half] = static_cast<float>(x0 * s + x1 * c);
      }
    }
  }
}

/// Grouped causal dynamic convolution, one side (0: before the mixer,
/// 1: after it). base [side][tap][hidden]; dynamic per token
/// [side][tap][group].
inline std::vector<float> DynamicConv(std::span<const float> input,
                                      std::span<const float> dynamic,
                                      const core::weights::TensorRef& base,
                                      std::size_t tokens, std::size_t hidden,
                                      std::size_t taps, std::size_t group_size,
                                      std::size_t side) {
  const std::size_t groups = hidden / group_size;
  std::vector<float> out(tokens * hidden, 0.0F);
  for (std::size_t t = 0; t < tokens; ++t) {
    for (std::size_t c = 0; c < hidden; ++c) {
      double sum = 0;
      for (std::size_t tap = 0; tap < taps && tap <= t; ++tap) {
        const double weight =
            base.Get((side * taps + tap) * hidden + c) +
            dynamic[((t * 2 + side) * taps + tap) * groups + c / group_size];
        sum += weight * input[(t - tap) * hidden + c];
      }
      out[t * hidden + c] = static_cast<float>(sum);
    }
  }
  return out;
}

struct BlockOutput {
  std::vector<float> normalized;       ///< [block][hidden] after output_norm
  std::vector<float> selector_hidden;  ///< [block - 1][selector_rank]
};

class Drafter {
public:
  Drafter(const Weights& weights, std::uint32_t max_positions)
      : w_(weights), max_positions_(max_positions) {
    const auto& c = w_.config;
    kv_dim_ = std::size_t{c.num_key_value_heads} * c.head_dim;
    k_.assign(w_.dflash_config.num_layers,
              std::vector<float>(max_positions * kv_dim_, 0.0F));
    v_ = k_;
  }

  /// QwenDFlashGpuExecutor::InjectTargetContext*: K/V of `rows` feature rows
  /// ([rows][layers * hidden]) at absolute `position`.
  void Inject(std::span<const float> features, std::uint32_t position,
              std::uint32_t rows) {
    const auto& c = w_.config;
    const std::size_t hidden = c.hidden_size;
    const std::size_t width = w_.dflash_config.target_layer_ids.size() * hidden;
    if (position + rows > max_positions_ || features.size() < rows * width)
      throw std::invalid_argument("reference injection outside its cache");
    if (position != injected_)
      floor_ = position;
    auto fused = MatMul(w_.fc_projection, hidden, width, features, rows);
    RmsNorm(fused, w_.fc_norm, hidden);
    for (std::size_t l = 0; l < k_.size(); ++l) {
      const auto& layer = w_.layers[l].transformer;
      auto k = MatMul(layer.attn_k, kv_dim_, hidden, fused, rows);
      auto v = MatMul(layer.attn_v, kv_dim_, hidden, fused, rows);
      NormRope(k, layer.attn_k_norm, c.num_key_value_heads, c.head_dim,
               c.rotary_dim, c.rope_theta, position, rows);
      std::copy(k.begin(), k.end(), k_[l].begin() + position * kv_dim_);
      std::copy(v.begin(), v.end(), v_[l].begin() + position * kv_dim_);
    }
    injected_ = position + rows;
  }

  void Reset() { injected_ = floor_ = 0; }
  [[nodiscard]] std::uint32_t Injected() const { return injected_; }
  [[nodiscard]] std::uint32_t Floor() const { return floor_; }

  /// One block at `current_pos` from its embedded tokens ([block][hidden]:
  /// the anchor's row, then mask rows).
  [[nodiscard]] BlockOutput Block(std::span<const float> embeddings,
                                  std::uint32_t current_pos) const {
    const auto& c = w_.config;
    const auto& d = w_.dflash_config;
    const std::size_t hidden = c.hidden_size, ffn = c.intermediate_size;
    const std::size_t heads = c.num_attention_heads,
                      kv_heads = c.num_key_value_heads, hd = c.head_dim;
    const std::size_t q_dim = heads * hd;
    const std::size_t block = embeddings.size() / hidden;
    const std::size_t taps = d.conv_kernel_size, gs = d.conv_group_size;
    const std::size_t dyn = 2 * taps * (hidden / gs);
    if (block < 2 || block > d.block_size ||
        embeddings.size() != block * hidden)
      throw std::invalid_argument("reference block size");
    std::vector<float> x(embeddings.begin(), embeddings.end());
    for (std::size_t l = 0; l < d.num_layers; ++l) {
      const auto& dl = w_.layers[l];
      const auto& layer = dl.transformer;
      auto normed = x;
      RmsNorm(normed, layer.attn_norm, hidden);
      const auto attn_dynamic =
          MatMul(dl.attention_conv_projection, dyn, hidden, normed, block);
      const auto conv_in =
          DynamicConv(normed, attn_dynamic, dl.attention_conv_base, block,
                      hidden, taps, gs, 0);
      auto q = MatMul(layer.attn_q, q_dim, hidden, conv_in, block);
      auto k = MatMul(layer.attn_k, kv_dim_, hidden, conv_in, block);
      const auto v = MatMul(layer.attn_v, kv_dim_, hidden, conv_in, block);
      NormRope(q, layer.attn_q_norm, heads, hd, c.rotary_dim, c.rope_theta,
               current_pos, block);
      NormRope(k, layer.attn_k_norm, kv_heads, hd, c.rotary_dim, c.rope_theta,
               current_pos, block);
      const auto attention = Attend(l, q, k, v, current_pos, block);
      const auto projected =
          MatMul(layer.attn_output, hidden, q_dim, attention, block);
      const auto conv_out =
          DynamicConv(projected, attn_dynamic, dl.attention_conv_base, block,
                      hidden, taps, gs, 1);
      for (std::size_t i = 0; i < x.size(); ++i)
        x[i] += conv_out[i];

      normed = x;
      RmsNorm(normed, layer.ffn_norm, hidden);
      const auto ffn_dynamic =
          MatMul(dl.ffn_conv_projection, dyn, hidden, normed, block);
      const auto ffn_in = DynamicConv(normed, ffn_dynamic, dl.ffn_conv_base,
                                      block, hidden, taps, gs, 0);
      auto gate = MatMul(layer.ffn_gate, ffn, hidden, ffn_in, block);
      const auto up = MatMul(layer.ffn_up, ffn, hidden, ffn_in, block);
      for (std::size_t i = 0; i < gate.size(); ++i)
        gate[i] = gate[i] / (1.0F + std::exp(-gate[i])) * up[i];
      const auto down = MatMul(layer.ffn_down, hidden, ffn, gate, block);
      const auto ffn_out = DynamicConv(down, ffn_dynamic, dl.ffn_conv_base,
                                       block, hidden, taps, gs, 1);
      for (std::size_t i = 0; i < x.size(); ++i)
        x[i] += ffn_out[i];
    }
    BlockOutput out;
    out.normalized = x;
    RmsNorm(out.normalized, w_.output_norm, hidden);
    out.selector_hidden = MatMul(
        w_.selector_hidden, d.selector_rank, hidden,
        std::span<const float>(out.normalized).subspan(hidden), block - 1);
    return out;
  }

  /// The greedy selector chain (no sampler offsets): each step reranks the
  /// row's top_k logits over the generation vocabulary by the low-rank
  /// predecessor/successor term and proposes the best; the proposal is the
  /// next step's predecessor.
  [[nodiscard]] std::vector<std::uint32_t> GreedySelect(
      std::span<const float> logits, std::span<const float> selector_hidden,
      std::uint32_t anchor, std::size_t vocab,
      std::size_t generation_vocab) const {
    const auto& d = w_.dflash_config;
    const std::size_t rank = d.selector_rank;
    const std::size_t steps = selector_hidden.size() / rank;
    std::vector<std::uint32_t> tokens;
    std::uint32_t previous = anchor;
    std::vector<std::uint32_t> order(generation_vocab);
    for (std::size_t s = 0; s < steps; ++s) {
      const auto row = logits.subspan(s * vocab, generation_vocab);
      for (std::uint32_t i = 0; i < generation_vocab; ++i)
        order[i] = i;
      std::partial_sort(order.begin(), order.begin() + d.selector_top_k,
                        order.end(), [&](std::uint32_t a, std::uint32_t b) {
                          return row[a] > row[b] || (row[a] == row[b] && a < b);
                        });
      double best = -1e300;
      std::uint32_t chosen = order[0];
      for (std::size_t k = 0; k < d.selector_top_k; ++k) {
        const auto candidate = order[k];
        double score = row[candidate];
        for (std::size_t r = 0; r < rank; ++r)
          score += static_cast<double>(
                       w_.selector_predecessor.Get(previous * rank + r)) *
                   selector_hidden[s * rank + r] *
                   w_.selector_successor.Get(candidate * rank + r);
        if (score > best) {
          best = score;
          chosen = candidate;
        }
      }
      tokens.push_back(chosen);
      previous = chosen;
    }
    return tokens;
  }

private:
  [[nodiscard]] std::vector<float> Attend(std::size_t layer,
                                          std::span<const float> q,
                                          std::span<const float> block_k,
                                          std::span<const float> block_v,
                                          std::uint32_t current_pos,
                                          std::size_t block) const {
    const auto& c = w_.config;
    const auto& d = w_.dflash_config;
    const std::size_t heads = c.num_attention_heads, hd = c.head_dim;
    const std::size_t group = heads / c.num_key_value_heads;
    const std::uint32_t window = d.sliding_window;
    const std::uint32_t start = std::max(
        current_pos + 1 > window ? current_pos + 1 - window : 0U, floor_);
    const std::uint32_t history = std::min(current_pos, injected_);
    const double scale = 1.0 / std::sqrt(static_cast<double>(hd));
    std::vector<float> out(block * heads * hd, 0.0F);
    for (std::size_t t = 0; t < block; ++t) {
      const std::uint32_t query = current_pos + static_cast<std::uint32_t>(t);
      for (std::size_t h = 0; h < heads; ++h) {
        const std::size_t kvh = h / group;
        const float* qv = q.data() + (t * heads + h) * hd;
        std::vector<double> scores;
        std::vector<const float*> values;
        const auto add = [&](const float* key, const float* value) {
          double dot = 0;
          for (std::size_t i = 0; i < hd; ++i)
            dot += static_cast<double>(qv[i]) * key[i];
          scores.push_back(dot * scale);
          values.push_back(value);
        };
        for (std::uint32_t p = start; p < history; ++p) {
          if (query - p >= window)
            continue;
          add(k_[layer].data() + (p * kv_dim_) + kvh * hd,
              v_[layer].data() + (p * kv_dim_) + kvh * hd);
        }
        for (std::size_t j = 0; j < block; ++j) {
          const std::uint32_t key = current_pos + static_cast<std::uint32_t>(j);
          const std::uint32_t distance =
              query > key ? query - key : key - query;
          if (distance >= window || (d.causal && key > query))
            continue;
          add(block_k.data() + (j * kv_dim_) + kvh * hd,
              block_v.data() + (j * kv_dim_) + kvh * hd);
        }
        const double top = *std::max_element(scores.begin(), scores.end());
        double total = 0;
        for (auto& s : scores) {
          s = std::exp(s - top);
          total += s;
        }
        float* o = out.data() + (t * heads + h) * hd;
        for (std::size_t i = 0; i < hd; ++i) {
          double sum = 0;
          for (std::size_t n = 0; n < scores.size(); ++n)
            sum += scores[n] * values[n][i];
          o[i] = static_cast<float>(sum / total);
        }
      }
    }
    return out;
  }

  const Weights& w_;
  std::uint32_t max_positions_;
  std::size_t kv_dim_{0};
  std::vector<std::vector<float>> k_, v_;
  std::uint32_t injected_{0}, floor_{0};
};

}  // namespace gufo::test::dflash

#endif  // GUFO_TESTS_MODELS_QWEN4EXP_DFLASH_REFERENCE_HPP_
