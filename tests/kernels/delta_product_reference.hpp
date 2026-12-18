#pragma once
// Scalar oracle of a gated delta mixer, written from its definition (Gated
// DeltaNet; Gated DeltaProduct with `steps` delta updates per token). It
// shares no code with the kernels: the GPU operator tests compare against it.
//
// Per token: causal depthwise convolution (kernel 4, SiLU) over the row
// [q | k | v]; per value head h (key head h % k_heads)
//   q^ = q / sqrt(|q|^2 + eps), k^_s likewise,
//   decay = exp(a_h * softplus(alpha_h + dt_h)), beta_s = sigmoid(.),
//   S <- decay S;  for s: S <- S + beta_s (v_s - S k^_s) k^_s^T;
//   o = S q^ / sqrt(keys);
// then the output gate: RMSNorm(o) * w * act(z) (norm first) or
// RMSNorm(o * act(z)) * w (gate first), act = sigmoid or SiLU.
// Arithmetic is double; inputs and outputs are float.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace gufo::tests::delta {

struct Heads {
  std::uint32_t k_heads, v_heads, keys, values, steps;
  [[nodiscard]] std::size_t Channels() const {
    return std::size_t{1 + steps} * k_heads * keys +
           std::size_t{steps} * v_heads * values;
  }
  [[nodiscard]] std::size_t GateRows() const {
    return std::size_t{1 + steps} * v_heads;
  }
  [[nodiscard]] std::size_t StateFloats() const {
    return std::size_t{v_heads} * values * keys;
  }
  [[nodiscard]] std::size_t OutFloats() const {
    return std::size_t{v_heads} * values;
  }
};

struct Gate {
  bool silu = false;        // false: sigmoid
  bool gate_first = false;  // false: RMSNorm, weight, then gate
  bool head_weights = false;
  double eps = 1e-6;       // key/query L2 normalization
  double norm_eps = 1e-6;  // head RMSNorm
};

struct Weights {
  std::vector<float> conv;   // [channels][4], tap 3 the current token
  std::vector<float> a, dt;  // [v_heads]
  std::vector<float> norm;   // [values] or [v_heads][values]
};

/// Recurrent state [v_heads][values][keys] and the last three convolution
/// inputs [3][channels], oldest first.
struct State {
  std::vector<float> s, history;
};

inline double Sigmoid(double x) {
  return 1.0 / (1.0 + std::exp(-x));
}
inline double Softplus(double x) {
  return x > 20.0 ? x : std::log1p(std::exp(x));
}

/// One value head's recurrence on a [values][keys] state: decay once, then
/// each step's delta update with an already-normalized key. Returns S q^ /
/// sqrt(keys) after the last step.
inline std::vector<double> HeadStep(std::span<double> s, std::uint32_t keys,
                                    std::uint32_t values, double decay,
                                    std::span<const std::vector<double>> k,
                                    std::span<const std::vector<double>> v,
                                    std::span<const double> beta,
                                    std::span<const double> q) {
  for (double& x : s)
    x *= decay;
  for (std::size_t step = 0; step < k.size(); ++step) {
    for (std::uint32_t r = 0; r < values; ++r) {
      double* row = s.data() + std::size_t{r} * keys;
      double predicted = 0;
      for (std::uint32_t i = 0; i < keys; ++i)
        predicted += row[i] * k[step][i];
      const double gain = beta[step] * (v[step][r] - predicted);
      for (std::uint32_t i = 0; i < keys; ++i)
        row[i] += gain * k[step][i];
    }
  }
  std::vector<double> o(values);
  const double scale = 1.0 / std::sqrt(static_cast<double>(keys));
  for (std::uint32_t r = 0; r < values; ++r) {
    double acc = 0;
    for (std::uint32_t i = 0; i < keys; ++i)
      acc += s[std::size_t{r} * keys + i] * q[i];
    o[r] = acc * scale;
  }
  return o;
}

inline std::vector<double> L2Normalized(std::span<const double> x, double eps) {
  double ss = 0;
  for (double v : x)
    ss += v * v;
  const double inv = 1.0 / std::sqrt(ss + eps);
  std::vector<double> out(x.begin(), x.end());
  for (double& v : out)
    v *= inv;
  return out;
}

/// The gated output of one head row `o` with gate row `z`.
inline void GateHead(std::span<const double> o, std::span<const float> z,
                     std::span<const float> w, const Gate& gate,
                     std::span<float> out) {
  const auto act = [&](double x) {
    return gate.silu ? x * Sigmoid(x) : Sigmoid(x);
  };
  std::vector<double> u(o.begin(), o.end());
  if (gate.gate_first)
    for (std::size_t i = 0; i < u.size(); ++i)
      u[i] *= act(z[i]);
  double ss = 0;
  for (double v : u)
    ss += v * v;
  const double inv =
      1.0 / std::sqrt(ss / static_cast<double>(u.size()) + gate.norm_eps);
  for (std::size_t i = 0; i < u.size(); ++i) {
    double v = u[i] * inv * w[i];
    if (!gate.gate_first)
      v *= act(z[i]);
    out[i] = static_cast<float>(v);
  }
}

/// One token: raw projected row `qkv` [Channels], gate row `z` [OutFloats],
/// raw alpha/beta row `ab` [GateRows]; advances `state` and writes `out`
/// [OutFloats].
inline void Token(const Heads& h, const Weights& w, const Gate& gate,
                  std::span<const float> qkv, std::span<const float> z,
                  std::span<const float> ab, State& state,
                  std::span<float> out) {
  const std::size_t channels = h.Channels();
  if (qkv.size() < channels || state.history.size() != 3 * channels ||
      state.s.size() != h.StateFloats() || w.conv.size() != 4 * channels)
    throw std::invalid_argument("delta oracle geometry");
  std::vector<double> y(channels);
  for (std::size_t c = 0; c < channels; ++c) {
    const double x[4] = {state.history[c], state.history[channels + c],
                         state.history[2 * channels + c], qkv[c]};
    double acc = 0;
    for (int i = 0; i < 4; ++i)
      acc += static_cast<double>(w.conv[c * 4 + i]) * x[i];
    y[c] = acc * Sigmoid(acc);
    state.history[c] = state.history[channels + c];
    state.history[channels + c] = state.history[2 * channels + c];
    state.history[2 * channels + c] = qkv[c];
  }
  const std::size_t k_base = std::size_t{h.k_heads} * h.keys;
  const std::size_t v_base = k_base * (1 + h.steps);
  std::vector<double> s(h.keys * std::size_t{h.values});
  for (std::uint32_t head = 0; head < h.v_heads; ++head) {
    const std::uint32_t kh = head % h.k_heads;
    const auto q = L2Normalized(
        std::span<const double>(y).subspan(std::size_t{kh} * h.keys, h.keys),
        gate.eps);
    std::vector<std::vector<double>> k, v;
    std::vector<double> beta;
    for (std::uint32_t step = 0; step < h.steps; ++step) {
      k.push_back(L2Normalized(
          std::span<const double>(y).subspan(
              k_base + (std::size_t{kh} * h.steps + step) * h.keys, h.keys),
          gate.eps));
      const auto vs = std::span<const double>(y).subspan(
          v_base + (std::size_t{head} * h.steps + step) * h.values, h.values);
      v.emplace_back(vs.begin(), vs.end());
      beta.push_back(Sigmoid(ab[h.v_heads + head * h.steps + step]));
    }
    const double decay = std::exp(static_cast<double>(w.a[head]) *
                                  Softplus(static_cast<double>(ab[head]) +
                                           static_cast<double>(w.dt[head])));
    float* head_state = state.s.data() + std::size_t{head} * s.size();
    for (std::size_t i = 0; i < s.size(); ++i)
      s[i] = head_state[i];
    const auto o = HeadStep(s, h.keys, h.values, decay, k, v, beta, q);
    for (std::size_t i = 0; i < s.size(); ++i)
      head_state[i] = static_cast<float>(s[i]);
    const auto row = std::size_t{head} * h.values;
    GateHead(o, z.subspan(row, h.values),
             std::span<const float>(w.norm).subspan(gate.head_weights ? row : 0,
                                                    h.values),
             gate, out.subspan(row, h.values));
  }
}

/// Tokens [0, n) of row-major inputs (rows `qkv_stride`, `z_stride` and
/// GateRows floats apart); returns the output rows [n][OutFloats].
inline std::vector<float> Tokens(const Heads& h, const Weights& w,
                                 const Gate& gate, std::span<const float> qkv,
                                 std::size_t qkv_stride,
                                 std::span<const float> z, std::size_t z_stride,
                                 std::span<const float> ab, std::uint32_t n,
                                 State& state) {
  std::vector<float> out(std::size_t{n} * h.OutFloats());
  for (std::uint32_t t = 0; t < n; ++t)
    Token(h, w, gate, qkv.subspan(t * qkv_stride, h.Channels()),
          z.subspan(t * z_stride, h.OutFloats()),
          ab.subspan(t * h.GateRows(), h.GateRows()), state,
          std::span(out).subspan(t * h.OutFloats(), h.OutFloats()));
  return out;
}

}  // namespace gufo::tests::delta
