// Operators of the Mistral 5 F32 reference against hand-computed tiny cases
// written here from the definition, independently of the operator code.

#include "src/models/mistral5/reference_ops.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "src/core/cpu_ops.hpp"
#include "src/core/quant/host_convert.hpp"
#include "tests/models/mistral5/fixture.hpp"

namespace c = gufo::models::mistral5::cpu;
namespace q = gufo::quant;

namespace {

void Near(double got, double want, const std::string& what,
          double tolerance = 1e-6) {
  Check(
      std::fabs(got - want) <= tolerance,
      what + ": got " + std::to_string(got) + ", want " + std::to_string(want));
}

void Same(float got, float want, const std::string& what) {
  Check(got == want, what + ": got " + std::to_string(got) + ", want " +
                         std::to_string(want));
}

void Mxfp4() {
  // e2m1 codes 0..7: 0, 0.5, 1, 1.5, 2, 3, 4, 6; bit 3 is the sign.
  const float values[8] = {0, 0.5F, 1, 1.5F, 2, 3, 4, 6};
  for (unsigned n = 0; n < 8; ++n) {
    Same(q::E2m1ToFloat(static_cast<std::uint8_t>(n)), values[n],
         "e2m1 " + std::to_string(n));
    Same(q::E2m1ToFloat(static_cast<std::uint8_t>(n | 8U)), -values[n],
         "e2m1 -" + std::to_string(n));
  }
  Same(q::E8m0ToFloat(127), 1.0F, "e8m0 127");
  Same(q::E8m0ToFloat(130), 8.0F, "e8m0 130");
  Same(q::E8m0ToFloat(125), 0.25F, "e8m0 125");
  Check(std::isnan(q::E8m0ToFloat(255)), "e8m0 255 is NaN");

  // Two 32-input blocks: scales 2 (128) and 0.25 (125).
  std::vector<std::uint8_t> packed(32, 0), scales = {128, 125};
  packed[0] = 0x21;   // low 1 (0.5), high 2 (1.0)
  packed[1] = 0x7F;   // low F (-6), high 7 (6)
  packed[16] = 0x9C;  // low C (-2), high 9 (-0.5)
  std::vector<float> out(64);
  c::DecodeMxfp4Row(packed.data(), scales.data(), 64, c::NibbleOrder::kLowFirst,
                    out.data());
  Same(out[0], 1.0F, "low-first 0");
  Same(out[1], 2.0F, "low-first 1");
  Same(out[2], -12.0F, "low-first 2");
  Same(out[3], 12.0F, "low-first 3");
  Same(out[4], 0.0F, "low-first 4");
  Same(out[32], -0.5F, "low-first 32 (second block)");
  Same(out[33], -0.125F, "low-first 33 (second block)");
  c::DecodeMxfp4Row(packed.data(), scales.data(), 64,
                    c::NibbleOrder::kHighFirst, out.data());
  Same(out[0], 2.0F, "high-first 0");
  Same(out[1], 1.0F, "high-first 1");
  Same(out[2], 12.0F, "high-first 2");
  Same(out[3], -12.0F, "high-first 3");
  Same(out[32], -0.125F, "high-first 32");
  Same(out[33], -0.5F, "high-first 33");
}

void E4m3() {
  const float sub = std::ldexp(1.0F, -9);  // smallest subnormal
  Check(q::FloatToE4m3SatRne(448.0F) == 0x7E, "448 is 0x7E");
  Check(q::FloatToE4m3SatRne(-448.0F) == 0xFE, "-448 is 0xFE");
  Check(q::FloatToE4m3SatRne(1.0F) == 0x38, "1 is 0x38");
  Check(q::FloatToE4m3SatRne(sub) == 0x01, "2^-9 is 0x01");
  Check(q::FloatToE4m3SatRne(std::ldexp(1.0F, -6)) == 0x08, "2^-6 is 0x08");
  Check(q::FloatToE4m3SatRne(-0.0F) == 0x80, "-0 keeps its sign");
  Check(q::FloatToE4m3SatRne(std::numeric_limits<float>::quiet_NaN()) == 0x7F,
        "NaN is 0x7F");
  Check(std::isnan(q::E4m3ToFloat(0x7F)) && std::isnan(q::E4m3ToFloat(0xFF)),
        "0x7F and 0xFF decode to NaN");
  Same(q::E4m3ToFloat(0x7E), 448.0F, "0x7E decodes to 448");
  Same(q::E4m3ToFloat(0x07), 7 * sub, "0x07 decodes to 7 * 2^-9");
  // Every finite code survives a round trip.
  for (unsigned b = 0; b < 256; ++b) {
    if ((b & 0x7FU) == 0x7FU)
      continue;
    const auto bits = static_cast<std::uint8_t>(b);
    Check(q::FloatToE4m3SatRne(q::E4m3ToFloat(bits)) == bits,
          "round trip of code " + std::to_string(b));
  }
  // Clamp to +-448.
  Same(c::RoundE4m3(500.0F), 448.0F, "500 clamps");
  Same(c::RoundE4m3(1e30F), 448.0F, "1e30 clamps");
  Same(c::RoundE4m3(-460.0F), -448.0F, "-460 clamps");
  // Ties to even among normals: 1.0625 sits between 1 (m 0) and 1.125 (m 1);
  // 432 between 416 (m 5) and 448 (m 6).
  Same(c::RoundE4m3(1.0625F), 1.0F, "1.0625 ties to 1");
  Same(c::RoundE4m3(1.1875F), 1.25F, "1.1875 ties to 1.25");
  Same(c::RoundE4m3(432.0F), 448.0F, "432 ties to 448");
  Same(c::RoundE4m3(1.07F), 1.125F, "1.07 rounds up");
  Same(c::RoundE4m3(240.0F), 240.0F, "240 exact");
  Same(c::RoundE4m3(250.0F), 256.0F, "250 rounds to 256");
  // Subnormals: multiples of 2^-9, ties to even, the top tie into 2^-6.
  Same(c::RoundE4m3(0.5F * sub), 0.0F, "half of 2^-9 ties to 0");
  Same(c::RoundE4m3(0.6F * sub), sub, "0.6 * 2^-9 rounds up");
  Same(c::RoundE4m3(1.5F * sub), 2 * sub, "1.5 * 2^-9 ties to 2");
  Same(c::RoundE4m3(2.5F * sub), 2 * sub, "2.5 * 2^-9 ties to 2");
  Same(c::RoundE4m3(-3.2F * sub), -3 * sub, "-3.2 * 2^-9");
  Same(c::RoundE4m3(7.5F * sub), 8 * sub, "7.5 * 2^-9 ties to 2^-6");
}

void Mxfp8() {
  // Weights: w / 0.5 rounded to e4m3, times 0.5. 0.1 / 0.5 = 0.2 = 1.6 * 2^-3
  // rounds to 1.625 * 2^-3.
  std::vector<float> row(32, 0.0F);
  row[0] = 3.0F;
  row[1] = 0.1F;
  row[2] = 300.0F;  // 600 clamps to 448
  const float scale = 0.5F;
  c::QuantizeMxfp8Weights(row, &scale, 32);
  Same(row[0], 3.0F, "weight 3");
  Same(row[1], 0.1015625F, "weight 0.1");
  Same(row[2], 224.0F, "weight 300 clamps to 448 * 0.5");

  // Activations: amax 1000 -> 1000 / 448 = 2.23 -> s = 4; 1000 / 4 = 250
  // rounds to 256. amax 896 -> 896 / 448 = 2 exactly -> s = 2.
  std::vector<float> x(96, 0.0F);
  x[0] = 1000.0F;
  x[1] = 1.0F;
  x[2] = 0.3F;  // 0.3 / 4 = 0.075 = 1.2 * 2^-4 -> 1.25 * 2^-4 -> 0.3125
  x[32] = 896.0F;
  x[33] = -1.1F;  // -0.55 = -1.1 * 2^-1 -> -1.125 * 2^-1 -> -1.125
  c::QuantizeMxfp8Activations(x, 32);
  Same(x[0], 1024.0F, "act 1000");
  Same(x[1], 1.0F, "act 1");
  Same(x[2], 0.3125F, "act 0.3");
  Same(x[32], 896.0F, "act 896");
  Same(x[33], -1.125F, "act -1.1");
  for (std::size_t i = 64; i < 96; ++i)
    Same(x[i], 0.0F, "zero block stays zero");
}

void Activation() {
  Same(c::ClampedSquaredRelu(-1.0F, 16.0F), 0.0F, "negative input");
  Same(c::ClampedSquaredRelu(0.0F, 16.0F), 0.0F, "zero");
  Near(c::ClampedSquaredRelu(1.0F, 16.0F), 0.9974015860557066, "x = 1");
  Near(c::ClampedSquaredRelu(20.0F, 16.0F), 184.21379425780924, "x = 20", 1e-4);
  Near(c::ClampedSquaredRelu(1e6F, 16.0F), 256.0, "large x saturates", 1e-4);
}

void Wide() {
  // Streams [3][2]; sigmoid(0) = 0.5, sigmoid(ln 3) = 0.75,
  // sigmoid(-ln 3) = 0.25.
  const float l3 = std::log(3.0F);
  std::vector<float> s = {1, 2, 10, 20, 100, 200};
  std::vector<float> read = {0, l3, -l3}, out(2);
  c::WideRead(s, read, out);
  Near(out[0], 0.5 * 1 + 0.75 * 10 + 0.25 * 100, "read 0", 1e-4);
  Near(out[1], 0.5 * 2 + 0.75 * 20 + 0.25 * 200, "read 1", 1e-4);
  // keep_s = 1 - 0.1 sigmoid(-retention_s): retention 0 -> 0.95,
  // ln 3 -> 1 - 0.1 * 0.25 = 0.975. gain_s = 2 sigmoid(write_s): 0 -> 1,
  // -ln 3 -> 0.5, ln 3 -> 1.5.
  std::vector<float> write = {0, -l3, l3}, retention = {0, l3, 0}, u = {4, -8};
  c::WideWrite(s, write, retention, 0.1F, u);
  Near(s[0], 0.95 * 1 + 4, "write s0[0]", 1e-5);
  Near(s[1], 0.95 * 2 - 8, "write s0[1]", 1e-5);
  Near(s[2], 0.975 * 10 + 0.5 * 4, "write s1[0]", 1e-5);
  Near(s[3], 0.975 * 20 - 0.5 * 8, "write s1[1]", 1e-5);
  Near(s[4], 0.95 * 100 + 1.5 * 4, "write s2[0]", 1e-4);
  Near(s[5], 0.95 * 200 - 1.5 * 8, "write s2[1]", 1e-4);

  // BF16 has 7 stored mantissa bits: 1 + 2^-9 is a quarter ulp (down),
  // 1 + 2^-8 half an ulp (ties to even 1), 1 + 3 * 2^-8 ties up to 1 + 2^-6.
  std::vector<float> b = {1.0F + std::ldexp(1.0F, -9),
                          1.0F + std::ldexp(1.0F, -8),
                          1.0F + 3 * std::ldexp(1.0F, -8)};
  c::RoundBf16(b);
  Same(b[0], 1.0F, "bf16 quarter ulp");
  Same(b[1], 1.0F, "bf16 tie to even");
  Same(b[2], 1.0F + std::ldexp(1.0F, -6), "bf16 tie up");
}

void Router() {
  const float l3 = std::log(3.0F);
  // p = [0.5, 0.5, 0.75, 0.25]; with the bias the choice scores are
  // [0.5, 0.8, 0.75, 0.85]: experts 1 and 3 although p ranks 2 first.
  std::vector<float> logits = {0, 0, l3, -l3}, bias = {0, 0.3F, 0, 0.6F};
  const auto r = c::SigmoidRoute(logits, bias, 2, 3.16F);
  Check(r.experts == std::vector<std::uint32_t>({1, 3}), "router picks 1, 3");
  Near(r.weights.at(0), 0.5 / 0.75 * 3.16, "weight of expert 1", 1e-5);
  Near(r.weights.at(1), 0.25 / 0.75 * 3.16, "weight of expert 3", 1e-5);
  // All tied: the lower index wins.
  std::vector<float> flat(6, 0.0F), none(6, 0.0F);
  const auto t = c::SigmoidRoute(flat, none, 3, 1.0F);
  Check(t.experts == std::vector<std::uint32_t>({0, 1, 2}), "tie: 0, 1, 2");
  Near(t.weights.at(0), 1.0 / 3.0, "tied weights renormalize", 1e-6);

  std::vector<float> scores = {1, 3, 3, 2, 0};
  Check(c::TopK(scores, 2) == std::vector<std::uint32_t>({1, 2}), "top2");
  Check(c::TopK(scores, 3) == std::vector<std::uint32_t>({1, 2, 3}), "top3");
  std::vector<float> tie = {5, 1, 1, 1};
  Check(c::TopK(tie, 2) == std::vector<std::uint32_t>({0, 1}), "boundary tie");
  Check(c::TopK(tie, 4).size() == 4 && c::TopK(tie, 9).size() == 4,
        "at most k positions keep them all");
}

// The definition's equivalent form: Gated DeltaNet over the expanded
// sequence, S <- a (I - beta k k^T)-applied update written as full matrix
// products: S <- a S (I - beta k k^T) + beta v k^T with a = exp(g) on
// sub-step 0 and 1 afterwards.
std::vector<double> ExpandedGdp(std::vector<double> S, std::size_t dv,
                                std::size_t dk, const std::vector<double>& k,
                                const std::vector<double>& v,
                                const std::vector<double>& beta, double g) {
  for (std::size_t j = 0; j < beta.size(); ++j) {
    const double a = j == 0 ? std::exp(g) : 1.0;
    std::vector<double> P(dk * dk);  // I - beta k k^T
    for (std::size_t r = 0; r < dk; ++r)
      for (std::size_t col = 0; col < dk; ++col)
        P[r * dk + col] =
            (r == col ? 1.0 : 0.0) - beta[j] * k[j * dk + r] * k[j * dk + col];
    std::vector<double> next(dv * dk, 0.0);
    for (std::size_t r = 0; r < dv; ++r)
      for (std::size_t col = 0; col < dk; ++col) {
        double acc = 0.0;
        for (std::size_t m = 0; m < dk; ++m)
          acc += S[r * dk + m] * P[m * dk + col];
        next[r * dk + col] =
            a * acc + beta[j] * v[j * dv + r] * k[j * dk + col];
      }
    S.swap(next);
  }
  return S;
}

void Gdp() {
  // n = 1, hand computed: S = 0, k = q = [1, 0], v = [2, 3], beta = 0.5:
  // S = 0.5 v k^T = [[1, 0], [1.5, 0]], o = S q / sqrt(2).
  {
    std::vector<float> S(4, 0.0F), qv = {1, 0}, k = {1, 0}, v = {2, 3},
                                   beta = {0.5F}, o(2);
    c::GdpStep(S, qv, k, v, beta, 0.0F, o);
    Near(S[0], 1.0, "n1 S00");
    Near(S[1], 0.0, "n1 S01");
    Near(S[2], 1.5, "n1 S10");
    Near(o[0], 1.0 / std::sqrt(2.0), "n1 o0");
    Near(o[1], 1.5 / std::sqrt(2.0), "n1 o1");
  }
  // n = 3, dk = 4, dv = 3, a non-zero state and decay, against the expanded
  // matrix form above.
  const std::size_t dk = 4, dv = 3, n = 3;
  std::vector<double> S0(dv * dk), k(n * dk), v(n * dv), qd(dk);
  for (std::size_t i = 0; i < S0.size(); ++i)
    S0[i] = 0.1 * std::sin(1.0 + static_cast<double>(i));
  for (std::size_t j = 0; j < n; ++j) {
    double norm = 0.0;
    for (std::size_t i = 0; i < dk; ++i)
      norm +=
          std::pow(std::cos(0.7 * static_cast<double>(j * dk + i) + 0.3), 2);
    for (std::size_t i = 0; i < dk; ++i)
      k[j * dk + i] = std::cos(0.7 * static_cast<double>(j * dk + i) + 0.3) /
                      std::sqrt(norm);
    for (std::size_t i = 0; i < dv; ++i)
      v[j * dv + i] = 0.5 - 0.25 * static_cast<double>(i + j);
  }
  for (std::size_t i = 0; i < dk; ++i)
    qd[i] = 0.5 * static_cast<double>(i % 2 ? 1 : -1);  // unit length
  const std::vector<double> beta = {0.3, 0.9, 0.6};
  const double g = -0.4;
  const auto want = ExpandedGdp(S0, dv, dk, k, v, beta, g);

  std::vector<float> S(S0.begin(), S0.end()), kf(k.begin(), k.end()),
      vf(v.begin(), v.end()), qf(qd.begin(), qd.end()),
      bf(beta.begin(), beta.end()), o(dv);
  c::GdpStep(S, qf, kf, vf, bf, static_cast<float>(g), o);
  for (std::size_t i = 0; i < S.size(); ++i)
    Near(S[i], want[i], "n3 state " + std::to_string(i), 1e-5);
  for (std::size_t r = 0; r < dv; ++r) {
    double sq = 0.0;
    for (std::size_t i = 0; i < dk; ++i)
      sq += want[r * dk + i] * qd[i];
    Near(o[r], sq / 2.0, "n3 out " + std::to_string(r), 1e-5);  // dk^-1/2
  }
}

void Indexer() {
  // q_0 . key = 5, q_1 . key = -3 -> ReLU 5, 0; 0.5 * 5 + 2 * 0 = 2.5.
  std::vector<float> qv = {1, 2, -1, 0}, w = {0.5F, 2.0F}, key = {3, 1};
  Near(c::IndexerScore(qv, w, key), 2.5, "indexer score");
  std::vector<float> key2 = {-1, 0};  // dots -1, 1 -> 0 + 2 * 1
  Near(c::IndexerScore(qv, w, key2), 2.0, "indexer score 2");
}

void Norms() {
  // LayerNorm: mean 2.5, variance 1.25.
  std::vector<float> x = {1, 2, 3, 4}, w = {1, 2, 1, 1}, b = {0, 0, 1, -1};
  gufo::core::cpu::LayerNorm(x, w.data(), b.data(), 0.0F);
  const double s = 1.0 / std::sqrt(1.25);
  Near(x[0], -1.5 * s, "layernorm 0", 1e-6);
  Near(x[1], -0.5 * s * 2, "layernorm 1", 1e-6);
  Near(x[2], 0.5 * s + 1, "layernorm 2", 1e-6);
  Near(x[3], 1.5 * s - 1, "layernorm 3", 1e-6);
  // RMSNorm: mean square 12.5.
  std::vector<float> r = {3, 4}, rw = {1, 2};
  gufo::core::cpu::RmsNorm(r, rw.data(), 0.0F);
  Near(r[0], 3 / std::sqrt(12.5), "rmsnorm 0");
  Near(r[1], 8 / std::sqrt(12.5), "rmsnorm 1");
}

void Parallel() {
  std::vector<int> hits(1000, 0);
  c::ParallelFor(hits.size(), 7, [&](std::size_t a, std::size_t b) {
    for (std::size_t i = a; i < b; ++i)
      ++hits[i];
  });
  bool once = true;
  for (const int h : hits)
    once = once && h == 1;
  Check(once, "ParallelFor covers each index once");
}

}  // namespace

int main() {
  Mxfp4();
  E4m3();
  Mxfp8();
  Activation();
  Wide();
  Router();
  Gdp();
  Indexer();
  Norms();
  Parallel();
  if (failures == 0)
    std::cout << "mistral5 reference ops: ok\n";
  return failures ? 1 : 0;
}
