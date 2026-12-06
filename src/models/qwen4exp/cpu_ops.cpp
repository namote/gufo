#include "src/models/qwen4exp/cpu_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "src/core/quant/ggml_dequant.hpp"
#include "src/models/qwen4exp/exl3_weights.hpp"

namespace gufo::models::qwen4exp::cpu {
namespace {

using core::GgmlType;

struct BlockQ5_1 {
  std::uint16_t d;
  std::uint16_t m;
  std::uint32_t qh;
  std::uint8_t qs[16];
};
static_assert(sizeof(BlockQ5_1) == 24);

void DequantizeQ5_1(const std::uint8_t* src, float* dst, std::size_t k) {
  for (std::size_t b = 0; b < k / 32; ++b) {
    BlockQ5_1 blk;
    std::memcpy(&blk, src + b * sizeof(BlockQ5_1), sizeof(BlockQ5_1));
    const float d = gufo::quant::Fp16ToFloat(blk.d);
    const float m = gufo::quant::Fp16ToFloat(blk.m);
    float* y = dst + b * 32;
    for (int j = 0; j < 16; ++j) {
      const int xh0 = ((blk.qh >> j) & 1U) << 4;
      const int xh1 = ((blk.qh >> (j + 16)) & 1U) << 4;
      y[j] = static_cast<float>((blk.qs[j] & 0x0F) | xh0) * d + m;
      y[j + 16] = static_cast<float>((blk.qs[j] >> 4) | xh1) * d + m;
    }
  }
}

}  // namespace

void DequantizeRow(const TensorRef& t, std::uint64_t e, std::uint64_t row,
                   float* out) {
  if (!t.exl3.empty()) {
    std::vector<float> x(t.cols), y(t.exl3[e].view.n);
    for (std::size_t i = 0; i < t.cols; ++i) {
      x[i] = 1;
      Exl3MatVec(t.exl3[e], x, y);
      out[i] = y[t.output_begin + row];
      x[i] = 0;
    }
    return;
  }
  const std::uint8_t* src = t.Expert(e) + row * t.RowBytes();
  const std::size_t k = t.cols;
  switch (t.type) {
    case GgmlType::kF32:
      std::memcpy(out, src, k * sizeof(float));
      break;
    case GgmlType::kF16:
      for (std::size_t i = 0; i < k; ++i) {
        std::uint16_t h = 0;
        std::memcpy(&h, src + 2 * i, 2);
        out[i] = gufo::quant::Fp16ToFloat(h);
      }
      break;
    case GgmlType::kBF16:
      for (std::size_t i = 0; i < k; ++i) {
        std::uint16_t h = 0;
        std::memcpy(&h, src + 2 * i, 2);
        const std::uint32_t bits = static_cast<std::uint32_t>(h) << 16;
        std::memcpy(out + i, &bits, 4);
      }
      break;
    case GgmlType::kQ8_0:
      gufo::quant::DequantizeQ8_0(src, out, k);
      break;
    case GgmlType::kQ5_1:
      DequantizeQ5_1(src, out, k);
      break;
    case GgmlType::kIQ4_NL:
      gufo::quant::DequantizeIQ4_NL(src, out, k);
      break;
    case GgmlType::kQ4_K:
      gufo::quant::DequantizeQ4_K(src, out, k);
      break;
    case GgmlType::kQ5_K:
      gufo::quant::DequantizeQ5_K(src, out, k);
      break;
    case GgmlType::kQ6_K:
      gufo::quant::DequantizeQ6_K(src, out, k);
      break;
    default:
      std::memset(out, 0, k * sizeof(float));
      break;
  }
}

float DotRow(const TensorRef& t, std::uint64_t e, std::uint64_t row,
             std::span<const float> x) {
  if (!t.exl3.empty()) {
    std::vector<float> y(t.exl3[e].view.n);
    Exl3MatVec(t.exl3[e], x, y);
    return y[t.output_begin + row];
  }
  std::vector<float> w(t.cols);
  DequantizeRow(t, e, row, w.data());
  double acc = 0.0;
  for (std::size_t i = 0; i < t.cols; ++i) {
    acc += static_cast<double>(w[i]) * x[i];
  }
  return static_cast<float>(acc);
}

void MatVec(const TensorRef& t, std::uint64_t e, std::span<const float> x,
            std::span<float> y) {
  if (!t.exl3.empty()) {
    std::vector<float> complete(t.exl3[e].view.n);
    Exl3MatVec(t.exl3[e], x, complete);
    std::copy_n(complete.begin() + t.output_begin, t.rows, y.begin());
    return;
  }
  const auto rows = static_cast<std::int64_t>(t.rows);
#pragma omp parallel
  {
    std::vector<float> w(t.cols);
#pragma omp for schedule(static)
    for (std::int64_t r = 0; r < rows; ++r) {
      DequantizeRow(t, e, static_cast<std::uint64_t>(r), w.data());
      double acc = 0.0;
      for (std::size_t i = 0; i < t.cols; ++i) {
        acc += static_cast<double>(w[i]) * x[i];
      }
      y[static_cast<std::size_t>(r)] = static_cast<float>(acc);
    }
  }
}

void RmsNorm(std::span<float> x, const float* w, float eps) {
  double ss = 0.0;
  for (float v : x) {
    ss += static_cast<double>(v) * v;
  }
  const float scale =
      1.0F /
      std::sqrt(static_cast<float>(ss / static_cast<double>(x.size())) + eps);
  for (std::size_t i = 0; i < x.size(); ++i) {
    x[i] = x[i] * scale * (w != nullptr ? w[i] : 1.0F);
  }
}

void L2Norm(std::span<float> x, float eps) {
  double ss = 0.0;
  for (float v : x) {
    ss += static_cast<double>(v) * v;
  }
  const float scale = 1.0F / std::sqrt(static_cast<float>(ss) + eps);
  for (float& v : x) {
    v *= scale;
  }
}

float Sigmoid(float x) noexcept {
  return 1.0F / (1.0F + std::exp(-x));
}
float Silu(float x) noexcept {
  return x * Sigmoid(x);
}
float Softplus(float x) noexcept {
  return x > 20.0F ? x : std::log1p(std::exp(x));
}

void Rope(float* x, std::uint32_t heads, std::uint32_t head_dim,
          std::uint32_t rotary_dim, std::uint32_t pos, float theta,
          const YarnRope& yarn) {
  const std::uint32_t half = rotary_dim / 2;
  for (std::uint32_t h = 0; h < heads; ++h) {
    float* v = x + static_cast<std::size_t>(h) * head_dim;
    for (std::uint32_t i = 0; i < half; ++i) {
      float freq = std::pow(theta, -2.0F * static_cast<float>(i) /
                                       static_cast<float>(rotary_dim));
      if (yarn.enabled != 0)
        freq *= YarnPairMultiplier(yarn, i);
      const float angle = static_cast<float>(pos) * freq;
      float c = std::cos(angle);
      float s = std::sin(angle);
      if (yarn.enabled != 0) {
        c *= yarn.mscale;
        s *= yarn.mscale;
      }
      const float a = v[i];
      const float b = v[i + half];
      v[i] = a * c - b * s;
      v[i + half] = a * s + b * c;
    }
  }
}

void GatedDeltaNetRow(const Config& config, const LayerWeights& l,
                      std::span<const float> qkv, std::span<const float> z,
                      std::span<const float> alpha, std::span<const float> beta,
                      std::span<float> history, std::span<float> state,
                      std::span<float> attn) {
  const std::uint32_t channels = config.SsmConvChannels();
  const std::uint32_t key_dim = config.SsmKeyDim();
  const std::uint32_t d = config.ssm_head_dim;
  const std::uint32_t kern = config.ssm_conv_kernel;

  // Causal depthwise conv over the last `kern` projections, then SiLU.
  const auto* conv_w = static_cast<const float*>(l.ssm_conv1d.data);
  std::vector<float> conv(channels);
  for (std::uint32_t ch = 0; ch < channels; ++ch) {
    float acc =
        conv_w[static_cast<std::size_t>(ch) * kern + kern - 1] * qkv[ch];
    for (std::uint32_t k = 0; k + 1 < kern; ++k) {
      acc += conv_w[static_cast<std::size_t>(ch) * kern + k] *
             history[static_cast<std::size_t>(k) * channels + ch];
    }
    conv[ch] = Silu(acc);
  }
  if (kern > 1) {
    std::copy(history.begin() + channels, history.end(), history.begin());
    std::copy(qkv.begin(), qkv.end(), history.end() - channels);
  }

  float* q = conv.data();
  float* k = conv.data() + key_dim;
  float* v = conv.data() + 2 * key_dim;
  for (std::uint32_t h = 0; h < config.ssm_num_k_heads; ++h) {
    cpu::L2Norm(std::span<float>(q + static_cast<std::size_t>(h) * d, d),
                config.rms_eps);
    cpu::L2Norm(std::span<float>(k + static_cast<std::size_t>(h) * d, d),
                config.rms_eps);
  }

  const auto* a = static_cast<const float*>(l.ssm_a.data);
  const auto* dt = static_cast<const float*>(l.ssm_dt.data);
  const auto* norm_w = static_cast<const float*>(l.ssm_norm.data);
  const float q_scale = 1.0F / std::sqrt(static_cast<float>(d));
  std::vector<float> u(d);
  for (std::uint32_t h = 0; h < config.ssm_num_v_heads; ++h) {
    // Value head h reads key head h % n_k_heads, the tiled layout the GGUF
    // converter permuted the value-side tensors into.
    const float* qh =
        q + static_cast<std::size_t>(h % config.ssm_num_k_heads) * d;
    const float* kh =
        k + static_cast<std::size_t>(h % config.ssm_num_k_heads) * d;
    const float* vh = v + static_cast<std::size_t>(h) * d;
    float* S = state.data() + static_cast<std::size_t>(h) * d * d;
    const float decay = std::exp(a[h] * cpu::Softplus(alpha[h] + dt[h]));
    const float b = Sigmoid(beta[h]);
    // S[j][i]: j over value dim, i over key dim.
    for (std::uint32_t j = 0; j < d; ++j) {
      float* row = S + static_cast<std::size_t>(j) * d;
      double acc = 0.0;
      for (std::uint32_t i = 0; i < d; ++i) {
        row[i] *= decay;
        acc += static_cast<double>(row[i]) * kh[i];
      }
      u[j] = static_cast<float>(acc);
    }
    float* o = attn.data() + static_cast<std::size_t>(h) * d;
    for (std::uint32_t j = 0; j < d; ++j) {
      const float delta = (vh[j] - u[j]) * b;
      float* row = S + static_cast<std::size_t>(j) * d;
      double acc = 0.0;
      for (std::uint32_t i = 0; i < d; ++i) {
        row[i] += delta * kh[i];
        acc += static_cast<double>(row[i]) * qh[i];
      }
      o[j] = static_cast<float>(acc) * q_scale;
    }
    // Per-head RMSNorm, then the sigmoid output gate (Qwen3.5 used SiLU).
    cpu::RmsNorm(std::span<float>(o, d), norm_w, config.rms_eps);
    for (std::uint32_t j = 0; j < d; ++j) {
      o[j] *= Sigmoid(z[static_cast<std::size_t>(h) * d + j]);
    }
  }
}

}  // namespace gufo::models::qwen4exp::cpu
