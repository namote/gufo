#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

#include "src/models/inkling2/hip/dspark.hpp"
#include "src/models/inkling2/hip/fast.hpp"
#include "src/models/inkling2/hip/kernels.hpp"
#include "tests/models/qwen/hip/support/device_buffer.hpp"

namespace {
namespace fs = gufo::models::inkling2::fast;
namespace kk = gufo::models::inkling2::hip;
using gufo::test::DeviceBuffer;

struct Weights {
  int k;
  std::vector<std::uint8_t> blocks;
  Weights(int rows, int columns)
      : k(columns), blocks(rows * (columns / 32) * 34) {
    for (int b = 0; b < rows * k / 32; ++b) {
      const std::uint16_t d = b % 2 ? 0x3000 : 0x3400;  // F16 1/8 or 1/4
      blocks[34 * b] = static_cast<std::uint8_t>(d);
      blocks[34 * b + 1] = static_cast<std::uint8_t>(d >> 8);
      for (int i = 0; i < 32; ++i)
        blocks[34 * b + 2 + i] =
            static_cast<std::uint8_t>((37 * b + 23 * i) % 251 - 125);
    }
  }
  float operator()(int row, int c) const {
    const int b = row * (k / 32) + c / 32;
    const float d = blocks[34 * b + 1] == 0x30 ? 0.125f : 0.25f;
    return d * std::bit_cast<std::int8_t>(blocks[34 * b + 2 + c % 32]);
  }
};

struct Dot {
  double f32, bound;
};
enum class Activation { F32, Residual16, Single32 };
Dot CpuDot(const Weights& weights, int row, const float* x, Activation act) {
  float reference = 0;
  double magnitude = 0, input_error = 0;
  const int group = act == Activation::Single32 ? 32 : 16;
  for (int g = 0; g < weights.k; g += group) {
    float peak = 0;
    for (int i = g; i < g + group; ++i)
      peak = std::max(peak, std::abs(x[i]));
    // Scale = peak/127 in the main plane. The residual plane rounds at
    // scale/254. Bound the missing input contribution for each actual weight.
    double remainder = act == Activation::F32 ? 0.0 : peak / (2.0 * 127);
    if (act == Activation::Residual16)
      remainder /= 254;
    for (int i = g; i < g + group; ++i) {
      const float w = weights(row, i);
      reference = std::fma(w, x[i], reference);
      magnitude += std::abs(double(w) * x[i]);
      input_error += std::abs(w) * remainder;
    }
  }
  return {reference, input_error + (weights.k + 4) *
                                       std::numeric_limits<float>::epsilon() *
                                       magnitude};
}

bool Check(const char* op, int t, int r, float got, Dot cpu,
           double& max_error) {
  const double error = std::abs(double(got) - cpu.f32);
  if (!std::isfinite(got) || error > cpu.bound) {
    std::fprintf(stderr, "%s token %d row %d: got %.9g F32 %.9g bound %.6g\n",
                 op, t, r, got, cpu.f32, cpu.bound);
    return false;
  }
  max_error = std::max(max_error, error);
  return true;
}

bool Projections(int tokens) {
  constexpr int k = 96, m1 = 17, m2 = 9, ldx = 2 * k + 3, ldy = m1 + m2 + 7;
  Weights w(m1 + m2, k);
  std::vector<float> x(tokens * ldx);
  for (int t = 0; t < tokens; ++t)
    for (int c = 0; c < 2 * k; ++c)
      x[t * ldx + c] =
          (c / 16 + t) % 5 ? std::sin(float(17 * t + 3 * c)) * 0.7f : 0;
  DeviceBuffer<std::uint8_t> dw(w.blocks), qa(tokens * 2 * 2 * k);
  DeviceBuffer<float> dx(x), qs(tokens * 2 * 2 * (k / 16));
  std::vector<float> initial(tokens * ldy,
                             std::numeric_limits<float>::quiet_NaN());
  DeviceBuffer<float> raw(initial), packed(initial), direct(initial);
  fs::ProjSpec p{};
  p.n = 2;
  p.m[0] = m1;
  p.m[1] = m2;
  p.w[0] = dw.data();
  p.w[1] = dw.data() + (m1 * k / 32) * 34;
  p.in[0] = 1;
  fs::ProjMulti(nullptr, p, k, dx.data(), raw.data(), tokens, ldx, ldy);
  fs::QuantRows(nullptr, k, dx.data(), 2, ldx, tokens, qa.data(), qs.data());
  fs::ProjMma(nullptr, p, k, qa.data(), qs.data(), 2, packed.data(), tokens,
              ldx, ldy, dx.data());
  for (int i = 0; i < 2; ++i)
    kk::Gemm(nullptr, kk::kTQ8_0, p.w[i], p.m[i], k, dx.data() + p.in[i] * k,
             ldx, direct.data() + (i ? m1 : 0), ldy, tokens);
  const auto a = raw.CopyToHost(), b = packed.CopyToHost(),
             c = direct.CopyToHost();
  double mx[3]{};
  for (int t = 0; t < tokens; ++t)
    for (int r = 0; r < ldy; ++r) {
      const int i = t * ldy + r;
      if (r >= m1 + m2) {
        if (!std::isnan(a[i]) || !std::isnan(b[i]) || !std::isnan(c[i]))
          return false;
        continue;
      }
      const auto* xr = x.data() + t * ldx + (r < m1 ? k : 0);
      const auto cpu = CpuDot(w, r, xr, Activation::Residual16);
      if (!Check("raw", t, r, a[i], cpu, mx[0]) ||
          !Check("split", t, r, b[i], cpu, mx[1]) ||
          !Check("direct", t, r, c[i], CpuDot(w, r, xr, Activation::F32),
                 mx[2]))
        return false;
    }
  std::printf(
      "%d tokens: max F32 absolute errors, raw %.6g split %.6g direct %.6g\n",
      tokens, mx[0], mx[1], mx[2]);
  return true;
}

bool Routed(bool gate) {
  constexpr int tokens = 2, pairs = tokens * 8, m = 17, experts = 3;
  const int k = gate ? 2304 : 1152, n = gate ? tokens : pairs;
  Weights w(experts * m * (gate ? 2 : 1), k);
  std::vector<float> x(n * k), scale{0.7f, 0.3f, 0.5f}, route(pairs);
  std::vector<int> ids(pairs);
  for (int i = 0; i < n * k; ++i)
    x[i] = std::sin(1.2f * i) * 0.002f;
  for (int i = 0; i < pairs; ++i) {
    ids[i] = (i * 9 + 1) % 7 < 3 ? 2 : 0;  // empty expert 1
    route[i] = (1 + i % 3) * 0.125f;
  }
  DeviceBuffer<std::uint8_t> dw(w.blocks),
      scratch(n * (2 * k + 2 * k / 16 * sizeof(float)));
  DeviceBuffer<float> dx(x), ds(scale), dr(route);
  const std::vector<float> nan(pairs * m,
                               std::numeric_limits<float>::quiet_NaN());
  DeviceBuffer<float> raw(nan), grouped(nan);
  DeviceBuffer<int> di(ids), sorted(pairs), used(128), begin(128), size(128),
      nd(1);
  fs::MoeGroups g{sorted.data(), used.data(), begin.data(),
                  size.data(),   nd.data(),   scratch.data()};
  fs::MoeRouteGroup(nullptr, di.data(), pairs, g);
  fs::MoeQuantGrouped(nullptr, fs::kFmtQ8, dx.data(), n, k, g);
  if (gate) {
    fs::MoeGu(nullptr, fs::kFmtQ8, dw.data(), ds.data(), dx.data(), di.data(),
              raw.data(), m, 4, 25, tokens);
    fs::MoeGuGrouped(nullptr, fs::kFmtQ8, dw.data(), ds.data(), g, experts,
                     grouped.data(), m, 4, 25);
  } else {
    fs::MoeDownE(nullptr, fs::kFmtQ8, dw.data(), ds.data(), dx.data(),
                 di.data(), dr.data(), raw.data(), m, tokens);
    fs::MoeDownGrouped(nullptr, fs::kFmtQ8, dw.data(), ds.data(), g, experts,
                       dr.data(), grouped.data(), m);
  }
  const auto a = raw.CopyToHost(), b = grouped.CopyToHost();
  double mx = 0;
  for (int t = 0; t < pairs; ++t)
    for (int r = 0; r < m; ++r) {
      const int e = ids[t], row = e * (gate ? 2 : 1) * m + r;
      const float* input = x.data() + (gate ? t / 8 : t) * k;
      auto ref = CpuDot(w, row, input, Activation::Residual16);
      ref.f32 *= scale[e];
      ref.bound *= scale[e];
      if (gate) {
        const auto up = CpuDot(w, row + m, input, Activation::Residual16);
        const double u = up.f32 * scale[e], g = ref.f32;
        ref.f32 = 4 * std::tanh(g / 4) / (1 + std::exp(-g)) *
                  (25 * std::tanh(u / 25));
        // |d(4*tanh(g/4)*sigmoid(g))/dg| <= 2 and |d(25*tanh(u/25))/du| <= 1.
        ref.bound =
            2 * std::min(25.0, std::abs(u) + up.bound * scale[e]) * ref.bound +
            4 * up.bound * scale[e] +
            8 * std::numeric_limits<float>::epsilon() * std::abs(ref.f32);
      } else {
        ref.f32 *= route[t];
        ref.bound *= route[t];
      }
      if (!Check("routed raw", t, r, a[t * m + r], ref, mx) ||
          !Check("routed grouped", t, r, b[t * m + r], ref, mx))
        return false;
    }
  std::printf("routed %s max F32 absolute error %.6g\n",
              gate ? "gate/up" : "down", mx);
  return true;
}

bool Drafter() {
  constexpr int k = 96, m[] = {17, 9}, tokens = 17, padded = 32;
  Weights w(m[0] + m[1], k);
  std::vector<float> x(tokens * k);
  for (int t = 0; t < tokens; ++t)
    for (int c = 0; c < k; ++c)
      x[t * k + c] =
          (t + c / 32) % 5 ? float((c * 13 + 7 * t) % 41 - 20) / 32 : 0;
  DeviceBuffer<std::uint8_t> dw(w.blocks), qa(padded * k);
  DeviceBuffer<_Float16> half(tokens * k);
  DeviceBuffer<float> dx(x), qs(padded * (k / 32)),
      y0(std::vector<float>(tokens * m[0],
                            std::numeric_limits<float>::quiet_NaN())),
      y1(std::vector<float>(tokens * m[1],
                            std::numeric_limits<float>::quiet_NaN()));
  fs::CvtF16(nullptr, dx.data(), half.data(), tokens * k);
  const void* matrices[] = {dw.data(), dw.data() + m[0] * (k / 32) * 34};
  float* outputs[] = {y0.data(), y1.data()};
  gufo::models::inkling2::dsp::Gemv8N(nullptr, 2, matrices, m, k, half.data(),
                                      outputs, tokens, qa.data(), qs.data());
  const std::vector<float> y[] = {y0.CopyToHost(), y1.CopyToHost()};
  double mx = 0;
  for (int bank = 0; bank < 2; ++bank)
    for (int t = 0; t < tokens; ++t)
      for (int r = 0; r < m[bank]; ++r)
        if (!Check("drafter", t, r, y[bank][t * m[bank] + r],
                   CpuDot(w, r + (bank ? m[0] : 0), x.data() + t * k,
                          Activation::Single32),
                   mx))
          return false;
  std::printf("drafter separate K32 scales max F32 absolute error %.6g\n", mx);
  return true;
}

bool HalfItems() {
  // The second work item starts off a tile boundary; both channel and token
  // counts exercise masked WMMA lanes and the second 128-token strip.
  constexpr int k = 96, m = 65, tokens = 152;
  Weights w(m, k);
  std::vector<float> x(tokens * k);
  for (int i = 0; i < tokens * k; ++i)
    x[i] = float((i * 67) % 71 - 35) / 32;  // exactly representable in F16
  DeviceBuffer<std::uint8_t> dw(w.blocks);
  DeviceBuffer<float> dx(x),
      out(std::vector<float>(tokens * m,
                             std::numeric_limits<float>::quiet_NaN()));
  DeviceBuffer<std::uint16_t> half(tokens * k);
  DeviceBuffer<int> count(std::vector<int>{2}), expert(std::vector<int>{0, 0}),
      first(std::vector<int>{0, 17}), rows(std::vector<int>{17, tokens - 17});
  fs::CvtF16(nullptr, dx.data(), half.data(), tokens * k);
  fs::GemmDense(nullptr, dw.data(), m, k, half.data(), out.data(),
                {count.data(), expert.data(), first.data(), rows.data(), 2});
  const auto y = out.CopyToHost();
  double mx = 0;
  for (int t = 0; t < tokens; ++t)
    for (int r = 0; r < m; ++r)
      if (!Check("half", t, r, y[t * m + r],
                 CpuDot(w, r, x.data() + t * k, Activation::F32), mx))
        return false;
  std::printf("indexed half GEMM max F32 absolute error %.6g\n", mx);
  return true;
}
}  // namespace

int main() {
  for (const int n : {1, 2, 7, 9, 17})
    if (!Projections(n))
      return 1;
  return HalfItems() && Drafter() && Routed(true) && Routed(false) ? 0 : 1;
}
