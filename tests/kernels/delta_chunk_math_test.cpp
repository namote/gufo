// The chunked (WY) form of the gated delta recurrence that the chunked
// prefill kernel (src/kernels/rocm/recurrent/delta_chunks.hip) computes,
// written here on the host from its derivation and checked against the
// token-serial recurrence of the definition oracle (HeadStep).
//
// A Gated DeltaProduct of n steps over T tokens is Gated DeltaNet over the
// n*T sub-steps p = t*n + s: sub-step p has key k_{t,s}, value v_{t,s},
// beta_{t,s} and log-decay g_p = log(decay_t) for s == 0, 0 otherwise; the
// output of token t is read after sub-step t*n + n-1. Within a chunk of C
// sub-steps from state S0, with G_r = g_0 + ... + g_r (inclusive):
//   S_r = exp(G_r) S0 + sum_{m<=r} exp(G_r - G_m) w_m k_m^T,
//   w_r = beta_r (v_r - exp(G_r) S0 k_r - sum_{m<r} exp(G_r - G_m)(k_m.k_r)
//   w_m)
// so (I + A) W = beta (V - exp(G) K S0^T) with the strictly lower
//   A[r][m] = beta_r exp(G_r - G_m) (k_r . k_m),
// the output o_r = S_r q_r / sqrt(keys)
//   = (exp(G_r) S0 q_r + sum_{m<=r} exp(G_r - G_m)(q_r . k_m) w_m) /
//   sqrt(keys),
// and the state at any sub-step r (the chunk's end, or a checkpoint inside
// it) is S_r above. Every exponential is of a non-positive number.
//
// Checks: (1) in double arithmetic the chunked form equals the recurrence to
// rounding (the derivation); (2) with the kernel's precision (F16 WMMA
// operands: keys, queries, the S0 copy, the masked q.k products and the
// pseudo-values W; F32 accumulation, solve and decays) the error against the
// double recurrence stays within kChunkBound, the bound the GPU operator
// test (delta_chunk_ops_test) applies, for one-step 128x128 heads and
// three-step 128x64 heads, weak to strong decay, non-zero start states,
// passes of 1..4099 tokens and checkpoints inside and at chunk ends.
//
// The bound. States: worst absolute error over the row's RMS. Output rows:
// worst absolute error over the row's scale |S| |q| / sqrt(keys), |S| the
// RMS of the state rows' norms after the token (|q| = 1). An output row is
// a dot product S q; F16 keys and queries cannot resolve q.k below 2^-11 of
// |q| |k|, so where S q nearly cancels (strong decay leaves S close to
// w k^T, and q.k of random unit vectors spreads around 1/sqrt(keys)) its
// error relative to |S q| itself is unbounded (measured up to 4.5e-2 of the
// row RMS at 64 tokens of strong decay) while it stays bounded relative to
// the operands' scale. The quality pass judges the effect on the model.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "tests/kernels/delta_product_reference.hpp"

namespace {
using gufo::tests::delta::HeadStep;

constexpr std::uint32_t kKeys = 128;
constexpr std::uint32_t kChunk = 64;  // the kernel's sub-steps per chunk
// The bound above. F16 operands round at 2^-11 = 4.9e-4 relative.
constexpr double kChunkBound = 4e-3;

std::uint32_t Next(std::uint32_t* state) {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}
double Uniform(std::uint32_t* state) {
  return static_cast<double>(Next(state) & 0xFFFFFFU) / 8388608.0 - 1.0;
}

/// One value head's prepared inputs (normalized keys and queries, values,
/// betas and log-decays per token) and its start state [values][keys].
struct Head {
  std::uint32_t values, steps, tokens;
  std::vector<double> q, k, v, beta, log_decay, s0;
};

enum class Decay { kWeak, kMixed, kStrong };

Head MakeHead(std::uint32_t values, std::uint32_t steps, std::uint32_t tokens,
              Decay decay, std::uint32_t seed) {
  Head h{values, steps, tokens, {}, {}, {}, {}, {}, {}};
  const auto normalized = [&](std::vector<double>& out) {
    std::vector<double> x(kKeys);
    double ss = 0;
    for (auto& e : x) {
      e = Uniform(&seed);
      ss += e * e;
    }
    for (auto e : x)
      out.push_back(e / std::sqrt(ss + 1e-6));
  };
  // a = -exp(A_log) with A_log in (-1, 1); the gate logit's range sets the
  // regime: softplus of about -10 (weak) to +12 (strong, decays near e^-30).
  const double a = -std::exp(Uniform(&seed));
  for (std::uint32_t t = 0; t < tokens; ++t) {
    normalized(h.q);
    for (std::uint32_t s = 0; s < steps; ++s) {
      normalized(h.k);
      for (std::uint32_t j = 0; j < values; ++j)
        h.v.push_back(2.0 * Uniform(&seed));
      h.beta.push_back(1.0 / (1.0 + std::exp(-3.0 * Uniform(&seed))));
    }
    const double center = decay == Decay::kWeak     ? -10.0
                          : decay == Decay::kStrong ? 10.0
                                                    : 0.0;
    const double x = center + 2.0 * Uniform(&seed);
    h.log_decay.push_back(a * (x > 20.0 ? x : std::log1p(std::exp(x))));
  }
  for (std::uint32_t i = 0; i < values * kKeys; ++i)
    h.s0.push_back(0.5 * Uniform(&seed));
  return h;
}

struct Result {
  std::vector<double> out;         // [tokens][values]
  std::vector<double> state;       // [values][keys]
  std::vector<double> checkpoint;  // the state after `checkpoint` tokens
  std::vector<double> scale;       // [tokens]: |S| |q| / sqrt(keys)
};

/// The definition: token-serial recurrence in double.
Result Recurrence(const Head& h, std::uint32_t checkpoint) {
  Result res{{}, h.s0, {}, {}};
  for (std::uint32_t t = 0; t < h.tokens; ++t) {
    std::vector<std::vector<double>> k, v;
    for (std::uint32_t s = 0; s < h.steps; ++s) {
      const auto p = std::size_t{t} * h.steps + s;
      k.emplace_back(h.k.begin() + p * kKeys, h.k.begin() + (p + 1) * kKeys);
      v.emplace_back(h.v.begin() + p * h.values,
                     h.v.begin() + (p + 1) * h.values);
    }
    const auto o =
        HeadStep(res.state, kKeys, h.values, std::exp(h.log_decay[t]), k, v,
                 std::span(h.beta).subspan(std::size_t{t} * h.steps, h.steps),
                 std::span(h.q).subspan(std::size_t{t} * kKeys, kKeys));
    res.out.insert(res.out.end(), o.begin(), o.end());
    double ss = 0;
    for (const double x : res.state)
      ss += x * x;
    res.scale.push_back(std::sqrt(ss / h.values / kKeys));
    if (t + 1 == checkpoint)
      res.checkpoint = res.state;
  }
  return res;
}

/// F16 round to nearest even (normal and subnormal range; the operands here
/// stay far below 65504).
double RoundHalf(double x) {
  if (x == 0 || !std::isfinite(x))
    return x;
  int e = 0;
  std::frexp(x, &e);  // |x| in [2^(e-1), 2^e)
  const double ulp = std::ldexp(1.0, std::max(e - 1, -14) - 10);
  return std::nearbyint(x / ulp) * ulp;
}

/// The chunked form. `Acc` is the accumulation type (double: exact check;
/// float: the kernel's F32), `half` rounds the WMMA operands to F16 where
/// the kernel does.
template<typename Acc>
Result Chunked(const Head& h, std::uint32_t checkpoint, bool half) {
  const auto op = [&](double x) -> Acc {
    return static_cast<Acc>(half ? RoundHalf(static_cast<Acc>(x)) : x);
  };
  const std::uint32_t dv = h.values, n = h.steps;
  const std::size_t total = std::size_t{h.tokens} * n;
  const std::size_t ck_end =
      checkpoint ? std::size_t{checkpoint} * n - 1 : total + kChunk;
  Result res{std::vector<double>(std::size_t{h.tokens} * dv), {}, {}, {}};
  std::vector<Acc> S(h.s0.begin(), h.s0.end());
  const Acc scale = Acc(1) / std::sqrt(Acc(kKeys));
  std::vector<Acc> K(kChunk * kKeys), Q(kChunk * kKeys), V(kChunk * dv),
      beta(kChunk), G(kChunk), A(kChunk * kChunk), P(kChunk * kChunk),
      W(kChunk * dv), KS(kChunk * dv), QS(kChunk * dv), S0h(dv * kKeys);
  for (std::size_t base = 0; base < total; base += kChunk) {
    // Gather the chunk's sub-steps; past the pass they are zero (beta 0,
    // gate 0), which leaves the state and the earlier rows unchanged.
    Acc running = 0;
    for (std::uint32_t r = 0; r < kChunk; ++r) {
      const std::size_t p = base + r;
      const bool live = p < total;
      const std::size_t t = p / n, s = p % n;
      for (std::uint32_t i = 0; i < kKeys; ++i) {
        K[r * kKeys + i] = live ? op(h.k[p * kKeys + i]) : 0;
        Q[r * kKeys + i] = live ? op(h.q[t * kKeys + i]) : 0;
      }
      for (std::uint32_t j = 0; j < dv; ++j)
        V[r * dv + j] = live ? static_cast<Acc>(h.v[p * dv + j]) : 0;
      beta[r] = live ? static_cast<Acc>(h.beta[p]) : 0;
      running += live && s == 0 ? static_cast<Acc>(h.log_decay[t]) : Acc(0);
      G[r] = running;
    }
    for (std::size_t e = 0; e < S.size(); ++e)
      S0h[e] = op(S[e]);
    // A (strictly lower, F32) and P (lower with diagonal, an F16 operand).
    for (std::uint32_t r = 0; r < kChunk; ++r)
      for (std::uint32_t m = 0; m < kChunk; ++m) {
        Acc kk = 0, qk = 0;
        for (std::uint32_t i = 0; i < kKeys; ++i) {
          kk += K[r * kKeys + i] * K[m * kKeys + i];
          qk += Q[r * kKeys + i] * K[m * kKeys + i];
        }
        const Acc ratio = m <= r ? std::exp(G[r] - G[m]) : Acc(0);
        A[r * kChunk + m] = m < r ? beta[r] * ratio * kk : Acc(0);
        P[r * kChunk + m] = op(ratio * qk);
      }
    for (std::uint32_t r = 0; r < kChunk; ++r)
      for (std::uint32_t j = 0; j < dv; ++j) {
        Acc ks = 0, qs = 0;
        for (std::uint32_t i = 0; i < kKeys; ++i) {
          ks += K[r * kKeys + i] * S0h[j * kKeys + i];
          qs += Q[r * kKeys + i] * S0h[j * kKeys + i];
        }
        KS[r * dv + j] = ks;
        QS[r * dv + j] = qs;
      }
    // (I + A) W = beta (V - exp(G) K S0^T), forward substitution in F32 by
    // 16-row blocks as the kernel orders it: earlier blocks first, then the
    // block's own rows.
    for (std::uint32_t r = 0; r < kChunk; ++r)
      for (std::uint32_t j = 0; j < dv; ++j)
        W[r * dv + j] =
            beta[r] * (V[r * dv + j] - std::exp(G[r]) * KS[r * dv + j]);
    for (std::uint32_t b = 0; b < kChunk / 16; ++b) {
      for (std::uint32_t r = 16 * b; r < 16 * b + 16; ++r)
        for (std::uint32_t j = 0; j < dv; ++j) {
          Acc x = W[r * dv + j];
          for (std::uint32_t m = 0; m < 16 * b; ++m)
            x -= A[r * kChunk + m] * W[m * dv + j];
          W[r * dv + j] = x;
        }
      for (std::uint32_t r = 16 * b; r < 16 * b + 16; ++r)
        for (std::uint32_t j = 0; j < dv; ++j) {
          Acc x = W[r * dv + j];
          for (std::uint32_t m = 16 * b; m < r; ++m)
            x -= A[r * kChunk + m] * W[m * dv + j];
          W[r * dv + j] = x;
        }
    }
    // Outputs at token ends.
    for (std::uint32_t r = 0; r < kChunk; ++r) {
      const std::size_t p = base + r;
      if (p >= total || p % n != n - 1)
        continue;
      for (std::uint32_t j = 0; j < dv; ++j) {
        Acc o = 0;
        for (std::uint32_t m = 0; m <= r; ++m)
          o += P[r * kChunk + m] * op(W[m * dv + j]);
        o += std::exp(G[r]) * QS[r * dv + j];
        res.out[(p / n) * dv + j] = static_cast<double>(o * scale);
      }
    }
    // The state at sub-step `last` of this chunk.
    const auto state_at = [&](std::uint32_t last) {
      std::vector<double> out(S.size());
      for (std::uint32_t j = 0; j < dv; ++j)
        for (std::uint32_t i = 0; i < kKeys; ++i) {
          Acc x = std::exp(G[last]) * S[j * kKeys + i];
          for (std::uint32_t m = 0; m <= last; ++m)
            x +=
                op(std::exp(G[last] - G[m]) * W[m * dv + j]) * K[m * kKeys + i];
          out[j * kKeys + i] = static_cast<double>(x);
        }
      return out;
    };
    if (ck_end >= base && ck_end < base + kChunk)
      res.checkpoint = state_at(static_cast<std::uint32_t>(ck_end - base));
    const auto next = state_at(kChunk - 1);
    std::copy(next.begin(), next.end(), S.begin());
  }
  res.state.assign(S.begin(), S.end());
  return res;
}

/// Worst absolute error over the reference RMS per `width` row.
double Error(std::span<const double> want, std::span<const double> got,
             std::size_t width, const std::string& what) {
  if (want.size() != got.size())
    throw std::runtime_error(what + ": size");
  double worst = 0;
  for (std::size_t g = 0; g < want.size(); g += width) {
    double ss = 0, err = 0;
    for (std::size_t i = g; i < g + width; ++i) {
      if (!std::isfinite(got[i]))
        throw std::runtime_error(what + ": non-finite");
      ss += want[i] * want[i];
      err = std::max(err, std::abs(want[i] - got[i]));
    }
    const double rms = std::sqrt(ss / static_cast<double>(width));
    worst = std::max(worst, rms > 1e-30 ? err / rms : err);
  }
  return worst;
}

/// Worst absolute error of output row t over scale[t].
double RowError(std::span<const double> want, std::span<const double> got,
                std::span<const double> scale, std::size_t width) {
  double worst = 0;
  for (std::size_t t = 0; t < scale.size(); ++t)
    for (std::size_t i = t * width; i < (t + 1) * width; ++i) {
      if (!std::isfinite(got[i]))
        throw std::runtime_error("non-finite row");
      worst = std::max(worst, std::abs(want[i] - got[i]) / scale[t]);
    }
  return worst;
}

double Compare(const Result& want, const Result& got, std::uint32_t values,
               const std::string& what) {
  double worst = RowError(want.out, got.out, want.scale, values);
  worst = std::max(worst, Error(want.state, got.state, kKeys, what + " state"));
  if (!want.checkpoint.empty())
    worst = std::max(worst, Error(want.checkpoint, got.checkpoint, kKeys,
                                  what + " checkpoint"));
  return worst;
}

}  // namespace

int main() {
  try {
    struct Shape {
      const char* name;
      std::uint32_t values, steps;
    };
    const Shape shapes[] = {{"gdn 128x128 n1", 128, 1},
                            {"gdp 128x64 n3", 64, 3}};
    const Decay decays[] = {Decay::kWeak, Decay::kMixed, Decay::kStrong};
    const char* decay_names[] = {"weak", "mixed", "strong"};
    double worst_exact = 0, worst_half = 0;
    std::uint32_t seed = 0x5EED;
    for (const auto& shape : shapes)
      for (std::uint32_t d = 0; d < 3; ++d)
        for (const std::uint32_t tokens :
             {1U, 7U, 63U, 64U, 65U, 2048U, 4099U}) {
          // The long passes run once (mixed decay) to keep the host check
          // short; they carry the error over many chunks.
          if (tokens > 65 && decays[d] != Decay::kMixed)
            continue;
          const Head h =
              MakeHead(shape.values, shape.steps, tokens, decays[d], ++seed);
          // A checkpoint inside a chunk, at a chunk end, and at the pass end;
          // the long passes one in their middle (the end state is checked
          // on every pass).
          std::vector<std::uint32_t> checkpoints{tokens > 65 ? tokens / 2
                                                             : tokens};
          for (const std::uint32_t c :
               {tokens / 2, kChunk / shape.steps, 2 * kChunk / shape.steps})
            if (tokens <= 65 && c >= 1 && c < tokens)
              checkpoints.push_back(c);
          for (const auto checkpoint : checkpoints) {
            const std::string what =
                std::string(shape.name) + " " + decay_names[d] +
                " T=" + std::to_string(tokens) + " checkpoint " +
                std::to_string(checkpoint);
            const auto want = Recurrence(h, checkpoint);
            if (tokens <= 2048) {
              const double exact =
                  Compare(want, Chunked<double>(h, checkpoint, false),
                          shape.values, what + " (double)");
              worst_exact = std::max(worst_exact, exact);
              if (!(exact <= 1e-10))
                throw std::runtime_error(what +
                                         ": chunked form differs from "
                                         "the recurrence by " +
                                         std::to_string(exact));
            }
            const double half =
                Compare(want, Chunked<float>(h, checkpoint, true), shape.values,
                        what + " (f16 operands)");
            worst_half = std::max(worst_half, half);
            if (!(half <= kChunkBound))
              throw std::runtime_error(what + ": f16-operand error " +
                                       std::to_string(half) + " above " +
                                       std::to_string(kChunkBound));
          }
        }
    std::cout << "delta_chunk_math_test passed: double " << worst_exact
              << ", f16 operands " << worst_half << " (bound " << kChunkBound
              << ")\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "delta_chunk_math_test failed: " << e.what() << '\n';
    return 1;
  }
}
