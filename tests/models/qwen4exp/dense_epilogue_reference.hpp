#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/models/qwen4exp/cpu_ops.hpp"

namespace gufo::tests::dense_epilogue {
namespace model = ::gufo::models::qwen4exp;

// Scale the error by the full-scale CPU signal, including the scale of
// normalized output heads. Inspect every live value for NaNs and bad stores.
template<class T>
void Check(std::span<const float> cpu, std::span<const T> gpu,
           const std::string& label, float tolerance = 0.01F) {
  if (cpu.size() != gpu.size() || cpu.empty())
    throw std::runtime_error(label + " invalid shape");
  float peak = 0, error = 0;
  for (std::size_t i = 0; i < cpu.size(); ++i) {
    if (!std::isfinite(cpu[i]) || !std::isfinite(float(gpu[i])))
      throw std::runtime_error(label + " nonfinite output at " +
                               std::to_string(i));
    peak = std::max(peak, std::abs(cpu[i]));
    error = std::max(error, std::abs(float(gpu[i]) - cpu[i]));
  }
  if (error > tolerance * peak)
    throw std::runtime_error(label + " exceeds F32 reference error budget");
}

// Apply the model epilogue to the independently tested projection. Raw GGUF
// Q/gate rows alternate by head. K and V each occupy a contiguous head bank.
template<class T>
void Attention(std::span<const float> projected, std::span<const float> gamma,
               std::span<const T> gpu, unsigned part, unsigned heads,
               unsigned kv_heads, unsigned start, const model::YarnRope& yarn) {
  constexpr unsigned d = 256, rotary = 64;
  const unsigned width = part < 2 ? heads : kv_heads;
  const unsigned stack = 2 * (heads + kv_heads) * d;
  std::vector<float> row(d);
  for (unsigned t = 0; t < projected.size() / stack; ++t)
    for (unsigned h = 0; h < width; ++h) {
      const unsigned source =
          part < 2 ? 2 * h + part : 2 * heads + (part - 2) * kv_heads + h;
      std::copy_n(projected.data() + std::size_t(t) * stack + source * d, d,
                  row.data());
      if (part == 0 || part == 2) {
        model::cpu::RmsNorm(row, gamma.data() + (part == 2 ? d : 0), 1e-6F);
        model::cpu::Rope(row.data(), 1, d, rotary, start + t, 1e7F, yarn);
      }
      Check<T>(row, gpu.subspan((std::size_t(t) * width + h) * d, d),
               "QKV epilogue");
    }
}

struct Gdn {
  std::vector<float> history, state, out, convolved;
  Gdn(unsigned kh, unsigned vh, unsigned d, std::span<const float> projected,
      std::span<const float> ab, std::span<const float> taps,
      std::span<const float> a, std::span<const float> dt,
      std::span<const float> norm, const std::vector<float>& initial_history,
      const std::vector<float>& initial_state)
      : history(initial_history), state(initial_state) {
    model::Config c;
    c.ssm_num_k_heads = kh;
    c.ssm_num_v_heads = vh;
    c.ssm_head_dim = d;
    c.ssm_conv_kernel = 4;
    c.rms_eps = 1e-6F;
    const unsigned channels = c.SsmConvChannels(), value = c.SsmValueDim(),
                   rows = channels + value;
    const std::size_t tokens = projected.size() / rows;
    model::LayerWeights w{};
    w.ssm_conv1d.data = taps.data();
    w.ssm_a.data = a.data();
    w.ssm_dt.data = dt.data();
    w.ssm_norm.data = norm.data();
    out.resize(tokens * value);
    convolved.resize(tokens * channels);
    for (std::size_t t = 0; t < tokens; ++t) {
      auto qkv = projected.subspan(t * rows, channels);
      for (unsigned r = 0; r < channels; ++r) {
        float acc = qkv[r] * taps[4 * r + 3];
        for (unsigned j = 0; j < 3; ++j)
          acc += history[j * channels + r] * taps[4 * r + j];
        convolved[t * channels + r] = model::cpu::Silu(acc);
      }
      model::cpu::GatedDeltaNetRow(
          c, w, qkv, projected.subspan(t * rows + channels, value),
          ab.subspan(t * 2 * vh, vh), ab.subspan((2 * t + 1) * vh, vh), history,
          state, std::span(out).subspan(t * value, value));
    }
  }
};
}  // namespace gufo::tests::dense_epilogue
