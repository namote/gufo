// Definition checks of the gated delta oracle (delta_product_reference.hpp)
// for one and three delta steps, 128 keys with 64 or 128 values.
#include "tests/kernels/delta_product_reference.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace gufo::tests::delta;

std::uint32_t Next(std::uint32_t* state) {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}
std::vector<float> Values(std::size_t count, std::uint32_t seed, float scale) {
  std::vector<float> out(count);
  for (auto& v : out)
    v = scale * (static_cast<float>(Next(&seed) & 0xFFFFU) / 32768.0F - 1.0F);
  return out;
}
void Require(bool ok, const std::string& what) {
  if (!ok)
    throw std::runtime_error(what);
}

struct Case {
  Heads heads;
  Weights weights;
  State state;
};
Case MakeCase(Heads h, std::uint32_t seed, bool head_weights) {
  Case c{h, {}, {}};
  c.weights.conv = Values(4 * h.Channels(), seed + 1, 0.5F);
  c.weights.a = Values(h.v_heads, seed + 2, 1.0F);
  for (auto& a : c.weights.a)
    a = -std::exp(a);
  c.weights.dt = Values(h.v_heads, seed + 3, 1.0F);
  c.weights.norm =
      Values(head_weights ? h.OutFloats() : h.values, seed + 4, 0.5F);
  for (auto& w : c.weights.norm)
    w += 1.0F;
  c.state.s = Values(h.StateFloats(), seed + 5, 0.1F);
  c.state.history = Values(3 * h.Channels(), seed + 6, 1.0F);
  return c;
}

// Three steps whose later betas are zero are the one-step mixer of the first
// step's keys and values, bit for bit.
void CheckLaterStepsVanish(std::uint32_t values) {
  const Heads three{2, 4, 128, values, 3}, one{2, 4, 128, values, 1};
  const std::uint32_t tokens = 5;
  auto big = MakeCase(three, 0x1000U + values, true);
  Case small{one, {}, {}};
  const auto qkv = Values(tokens * three.Channels(), 0x2000U, 1.0F);
  const auto z = Values(tokens * three.OutFloats(), 0x3000U, 2.0F);
  auto ab = Values(tokens * three.GateRows(), 0x4000U, 2.0F);
  // Project the one-step channels: q, then step 0's keys and values.
  std::vector<std::size_t> pick;
  for (std::size_t c = 0; c < std::size_t{three.k_heads} * 128; ++c)
    pick.push_back(c);
  for (std::uint32_t kh = 0; kh < three.k_heads; ++kh)
    for (std::uint32_t i = 0; i < 128; ++i)
      pick.push_back(three.k_heads * 128 + kh * 3 * 128 + i);
  for (std::uint32_t h = 0; h < three.v_heads; ++h)
    for (std::uint32_t i = 0; i < values; ++i)
      pick.push_back(4 * three.k_heads * 128 + h * 3 * values + i);
  Require(pick.size() == one.Channels(), "one-step channel count");
  small.weights = big.weights;
  small.weights.conv.clear();
  small.state.s = big.state.s;
  small.state.history.assign(3 * one.Channels(), 0.0F);
  for (std::size_t j = 0; j < pick.size(); ++j) {
    for (int i = 0; i < 4; ++i)
      small.weights.conv.push_back(big.weights.conv[pick[j] * 4 + i]);
    for (int r = 0; r < 3; ++r)
      small.state.history[r * one.Channels() + j] =
          big.state.history[r * three.Channels() + pick[j]];
  }
  std::vector<float> small_qkv, small_ab;
  for (std::uint32_t t = 0; t < tokens; ++t) {
    for (auto c : pick)
      small_qkv.push_back(qkv[t * three.Channels() + c]);
    float* row = ab.data() + t * three.GateRows();
    for (std::uint32_t h = 0; h < three.v_heads; ++h) {
      small_ab.push_back(row[h]);
      row[three.v_heads + h * 3 + 1] = -std::numeric_limits<float>::infinity();
      row[three.v_heads + h * 3 + 2] = -std::numeric_limits<float>::infinity();
    }
    for (std::uint32_t h = 0; h < three.v_heads; ++h)
      small_ab.push_back(row[three.v_heads + h * 3]);
  }
  const Gate gate{true, true, true, 1e-6, 1e-5};
  const auto a = Tokens(three, big.weights, gate, qkv, three.Channels(), z,
                        three.OutFloats(), ab, tokens, big.state);
  const auto b = Tokens(one, small.weights, gate, small_qkv, one.Channels(), z,
                        one.OutFloats(), small_ab, tokens, small.state);
  Require(a == b, "zero later betas: output differs from one step");
  Require(big.state.s == small.state.s,
          "zero later betas: state differs from one step");
}

// Gated DeltaProduct over T tokens is Gated DeltaNet over the 3T sub-steps
// with the gate on the first sub-step only and the output after the last.
void CheckExpandedSequence(std::uint32_t values) {
  const std::uint32_t keys = 128, steps = 3;
  std::vector<double> product(std::size_t{keys} * values),
      expanded(product.size());
  const auto init = Values(product.size(), 0x5000U + values, 0.1F);
  for (std::size_t i = 0; i < init.size(); ++i)
    product[i] = expanded[i] = init[i];
  std::uint32_t seed = 0x6000U;
  for (int t = 0; t < 4; ++t) {
    const auto q = L2Normalized(
        [&] {
          const auto r = Values(keys, ++seed, 1.0F);
          return std::vector<double>(r.begin(), r.end());
        }(),
        1e-6);
    std::vector<std::vector<double>> k, v;
    std::vector<double> beta;
    for (std::uint32_t s = 0; s < steps; ++s) {
      const auto kr = Values(keys, ++seed, 1.0F);
      k.push_back(
          L2Normalized(std::vector<double>(kr.begin(), kr.end()), 1e-6));
      const auto vr = Values(values, ++seed, 1.0F);
      v.emplace_back(vr.begin(), vr.end());
      beta.push_back(Sigmoid(Values(1, ++seed, 2.0F)[0]));
    }
    const double decay = std::exp(-0.3 * (t + 1));
    const auto o = HeadStep(product, keys, values, decay, k, v, beta, q);
    std::vector<double> e;
    for (std::uint32_t s = 0; s < steps; ++s)
      e = HeadStep(expanded, keys, values, s == 0 ? decay : 1.0,
                   std::span(k).subspan(s, 1), std::span(v).subspan(s, 1),
                   std::span(beta).subspan(s, 1), q);
    Require(o == e, "expanded sequence output");
    Require(product == expanded, "expanded sequence state");
  }
}

// With beta = 1 the last step's key retrieves its value exactly.
void CheckRetrieval(std::uint32_t values, std::uint32_t steps) {
  const std::uint32_t keys = 128;
  std::vector<double> s(std::size_t{keys} * values);
  const auto init = Values(s.size(), 0x7000U + values, 0.2F);
  s.assign(init.begin(), init.end());
  std::vector<std::vector<double>> k, v;
  std::uint32_t seed = 0x7100U;
  for (std::uint32_t i = 0; i < steps; ++i) {
    const auto kr = Values(keys, ++seed, 1.0F);
    k.push_back(L2Normalized(std::vector<double>(kr.begin(), kr.end()), 0));
    const auto vr = Values(values, ++seed, 1.0F);
    v.emplace_back(vr.begin(), vr.end());
  }
  const std::vector<double> beta(steps, 1.0);
  HeadStep(s, keys, values, 0.9, k, v, beta, k.back());
  for (std::uint32_t r = 0; r < values; ++r) {
    double got = 0;
    for (std::uint32_t i = 0; i < keys; ++i)
      got += s[std::size_t{r} * keys + i] * k.back()[i];
    Require(std::abs(got - v.back()[r]) < 1e-9, "unit beta retrieval");
  }
}

// A sigmoid gate of 0.5 halves the norm-first row; gate-first normalizes
// it away. Per-head weight rows equal to the shared row change nothing.
void CheckGate(std::uint32_t values) {
  const auto o_f = Values(values, 0x8000U + values, 1.0F);
  const std::vector<double> o(o_f.begin(), o_f.end());
  const std::vector<float> z(values, 0.0F);
  const auto w = Values(values, 0x8100U, 1.0F);
  std::vector<float> norm_first(values), gate_first(values);
  GateHead(o, z, w, {false, false, false, 1e-6, 0.0}, norm_first);
  GateHead(o, z, w, {false, true, false, 1e-6, 0.0}, gate_first);
  for (std::uint32_t i = 0; i < values; ++i)
    Require(std::abs(2.0 * norm_first[i] - gate_first[i]) <=
                1e-6 * std::abs(gate_first[i]) + 1e-12,
            "gate order");

  const Heads h{2, 4, 128, values, 3};
  auto shared = MakeCase(h, 0x9000U, false);
  auto per_head = shared;
  per_head.weights.norm.clear();
  for (std::uint32_t head = 0; head < h.v_heads; ++head)
    per_head.weights.norm.insert(per_head.weights.norm.end(),
                                 shared.weights.norm.begin(),
                                 shared.weights.norm.end());
  const auto qkv = Values(2 * h.Channels(), 0x9100U, 1.0F);
  const auto zr = Values(2 * h.OutFloats(), 0x9200U, 2.0F);
  const auto ab = Values(2 * h.GateRows(), 0x9300U, 2.0F);
  Gate gate{true, true, false, 1e-6, 1e-5};
  const auto a = Tokens(h, shared.weights, gate, qkv, h.Channels(), zr,
                        h.OutFloats(), ab, 2, shared.state);
  gate.head_weights = true;
  const auto b = Tokens(h, per_head.weights, gate, qkv, h.Channels(), zr,
                        h.OutFloats(), ab, 2, per_head.state);
  Require(a == b, "per-head weights");
}

}  // namespace

int main() {
  try {
    for (const std::uint32_t values : {64U, 128U}) {
      CheckLaterStepsVanish(values);
      CheckExpandedSequence(values);
      for (const std::uint32_t steps : {1U, 3U})
        CheckRetrieval(values, steps);
      CheckGate(values);
    }
  } catch (const std::exception& e) {
    std::cerr << "delta_product_reference_test: " << e.what() << '\n';
    return 1;
  }
  std::cout << "delta_product_reference_test: ok\n";
  return 0;
}
