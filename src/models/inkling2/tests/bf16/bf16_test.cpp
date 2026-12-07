#include "src/kernels/rocm/moe/dispatch.hpp"
// BF16 dense, expert, DSpark and WMMA projections against scalar products
// of the stored weights and input activations. Use --quick for smaller batches.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "src/models/inkling2/hip/dspark.hpp"
#include "src/models/inkling2/hip/fast.hpp"
#include "src/models/inkling2/hip/fast_bf16.hpp"
#include "src/models/inkling2/hip/kernels.hpp"
#include "src/models/inkling2/hip/prefill_bf16.hpp"

namespace {

namespace fs = gufo::models::inkling2::fast;
namespace kk = gufo::models::inkling2::hip;
namespace dsp = gufo::models::inkling2::dsp;

int g_failures = 0;
std::mt19937_64 g_rng(20261129);

void Check(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(e));
    std::exit(1);
  }
}

std::uint16_t Bf16Bits(float f) {  // round to nearest even
  std::uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<std::uint16_t>(u >> 16);
}
float Bf16Value(std::uint16_t b) {
  const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

std::vector<std::uint16_t> RandomBf16(std::size_t n, float scale) {
  std::normal_distribution<float> d(0.f, scale);
  std::vector<std::uint16_t> v(n);
  for (auto& x : v)
    x = Bf16Bits(d(g_rng));
  return v;
}
std::vector<float> RandomF32(std::size_t n, float scale) {
  std::normal_distribution<float> d(0.f, scale);
  std::vector<float> v(n);
  for (auto& x : v)
    x = d(g_rng);
  return v;
}

template<class T>
T* Up(const std::vector<T>& h) {
  void* p = nullptr;
  Check(hipMalloc(&p, std::max<std::size_t>(h.size() * sizeof(T), 16)),
        "malloc");
  if (!h.empty())
    Check(hipMemcpy(p, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice),
          "upload");
  return static_cast<T*>(p);
}
float* Zeros(std::size_t n) {
  void* p = nullptr;
  Check(hipMalloc(&p, std::max<std::size_t>(n * 4, 16)), "malloc");
  Check(hipMemset(p, 0, n * 4), "memset");
  return static_cast<float*>(p);
}
std::vector<float> Down(const float* d, std::size_t n) {
  std::vector<float> h(n);
  Check(hipDeviceSynchronize(), "sync");
  Check(hipMemcpy(h.data(), d, n * 4, hipMemcpyDeviceToHost), "download");
  return h;
}

// Error bound of an nt-term product sum: the split's relative error (2^-8
// per dropped term) plus F32 accumulation over k products.
double Bound(int nt, int k, double abs_sum) {
  return ((nt ? std::ldexp(1.0, -8 * nt) : 0.0) +
          4.0 * k * std::ldexp(1.0, -24)) *
             abs_sum +
         1e-30;
}

struct DotInput {
  const std::uint16_t* weight;
  const float* x;
  float scale = 1;
};

// Check every differing output against the CPU product. Matching routes
// still get independent samples in every token and every output channel.
template<class Inputs>
void CheckDots(const std::string& what, const std::vector<float>& a,
               const std::vector<float>& b, int tokens, int stride, int rows,
               int k, Inputs inputs, int terms = 0, float cap = 0,
               int offset = 0) {
  double max_error = 0.0;
  for (int t = 0; t < tokens; ++t) {
    for (int r = 0; r < rows; ++r) {
      const auto i = std::size_t(t) * stride + offset + r;
      if (a[i] == b[i] && std::isfinite(a[i]) && t && r != t % rows &&
          (r + t) % 127)
        continue;
      const auto [w, x, scale] = inputs(t, r);
      float dot = 0;
      double mag = 0;
      for (int c = 0; c < k; ++c) {
        const float weight = Bf16Value(w[c]);
        const double product = double(weight) * x[c];
        dot = std::fma(weight, x[c], dot);
        mag += std::abs(product);
      }
      const float value = static_cast<float>(dot) * scale;
      const float want = cap ? cap * std::tanh(value / cap) : value;
      const double err = std::max(std::abs(double(a[i]) - want),
                                  std::abs(double(b[i]) - want));
      const double bound = Bound(terms, k, std::abs(scale) * mag);
      if (!std::isfinite(a[i]) || !std::isfinite(b[i]) || !(err <= bound)) {
        std::fprintf(
            stderr,
            "%s token %d row %d: CPU %.9g routes %.9g %.9g bound %.4g\n",
            what.c_str(), t, r, want, a[i], b[i], bound);
        ++g_failures;
        return;
      }
      max_error = std::max(max_error, err);
    }
  }
  std::printf("%s max absolute CPU error %.6g\n", what.c_str(), max_error);
}

void TestDense(bool quick) {
  struct Case {
    int k, m;
  };
  const Case cases[] = {{2304, 3072}, {2304, 1025}, {3072, 2304}, {1152, 2304},
                        {9216, 2304}, {2304, 24},   {67, 35}};
  const int widths[] = {1, 2, 7, 8, 9, 16, 64, 300, 2048};
  for (const auto& c : cases) {
    const auto w = RandomBf16(static_cast<std::size_t>(c.m) * c.k, 0.05f);
    const std::uint16_t* dw = Up(w);
    for (const int nb : widths) {
      if (quick && nb > 64)
        continue;
      const int ldx = c.k + 4;  // strided tokens
      const int ldo = c.m + 3;
      const auto x = RandomF32(static_cast<std::size_t>(nb) * ldx, 1.f);
      const float* dx = Up(x);
      float* ref = Zeros(static_cast<std::size_t>(nb) * ldo);
      float* got = Zeros(static_cast<std::size_t>(nb) * ldo);
      kk::Gemm(nullptr, kk::kTBF16, dw, c.m, c.k, dx, ldx, ref, ldo, nb);
      fs::Bf16Gemv g{};
      g.k = c.k;
      g.x = dx;
      g.ldx = ldx;
      g.nb = nb;
      g.m[g.n++] = {.w = dw, .rows = c.m, .in = 0, .y = got, .ys = ldo};
      fs::GemvBf16(nullptr, g);
      const std::string what = "dense k" + std::to_string(c.k) + " m" +
                               std::to_string(c.m) + " nb" + std::to_string(nb);
      CheckDots(what, Down(ref, static_cast<std::size_t>(nb) * ldo),
                Down(got, static_cast<std::size_t>(nb) * ldo), nb, ldo, c.m,
                c.k, [&](int t, int r) {
                  return DotInput{w.data() + std::size_t(r) * c.k,
                                  x.data() + std::size_t(t) * ldx};
                });
      (void)hipFree(const_cast<float*>(dx));
      (void)hipFree(ref);
      (void)hipFree(got);
    }
    (void)hipFree(const_cast<std::uint16_t*>(dw));
  }
}

// The decode projection launch of a global visit: q, gate, rel from input 0,
// k and v from inputs 1 and 2, sink (input 0) and the conv taps (1, 2) with
// their own output strides.
void TestFused() {
  constexpr int K = 2304, kSIn = 3 * K, kSProj = 8576;
  struct M {
    int rows, in, off, ys;
  };
  const M ms[] = {{3072, 0, 0, kSProj},    {3072, 0, 3072, kSProj},
                  {384, 0, 6144, kSProj},  {1024, 1, 6528, kSProj},
                  {1024, 2, 7552, kSProj}, {24, 0, 0, 24},
                  {32, 1, 0, 64},          {32, 2, 32, 64}};
  for (const int nb : {1, 3, 8, 16, 64}) {
    const auto x = RandomF32(static_cast<std::size_t>(nb) * kSIn, 1.f);
    const float* dx = Up(x);
    float* proj_ref = Zeros(static_cast<std::size_t>(nb) * kSProj);
    float* proj_got = Zeros(static_cast<std::size_t>(nb) * kSProj);
    float* sink_ref = Zeros(static_cast<std::size_t>(nb) * 24);
    float* sink_got = Zeros(static_cast<std::size_t>(nb) * 24);
    float* dyn_ref = Zeros(static_cast<std::size_t>(nb) * 64);
    float* dyn_got = Zeros(static_cast<std::size_t>(nb) * 64);
    fs::Bf16Gemv g{};
    g.k = K;
    g.x = dx;
    g.ldx = kSIn;
    g.nb = nb;
    std::vector<const std::uint16_t*> keep;
    std::vector<std::vector<std::uint16_t>> weights;
    for (int i = 0; i < 8; ++i) {
      const auto& m = ms[i];
      weights.push_back(
          RandomBf16(static_cast<std::size_t>(m.rows) * K, 0.05f));
      const auto* dw = Up(weights.back());
      keep.push_back(dw);
      float* ref = (i < 5 ? proj_ref : i == 5 ? sink_ref : dyn_ref) + m.off;
      float* got = (i < 5 ? proj_got : i == 5 ? sink_got : dyn_got) + m.off;
      kk::Gemm(nullptr, kk::kTBF16, dw, m.rows, K, dx + m.in * K, kSIn, ref,
               m.ys, nb);
      g.m[g.n++] = {.w = dw, .rows = m.rows, .in = m.in, .y = got, .ys = m.ys};
    }
    fs::GemvBf16(nullptr, g);
    const std::string w = "fused nb" + std::to_string(nb);
    for (int i = 0; i < 8; ++i) {
      const auto& m = ms[i];
      const auto count = std::size_t(nb) * m.ys;
      CheckDots(
          w,
          Down(i < 5    ? proj_ref
               : i == 5 ? sink_ref
                        : dyn_ref,
               count),
          Down(i < 5    ? proj_got
               : i == 5 ? sink_got
                        : dyn_got,
               count),
          nb, m.ys, m.rows, K,
          [&](int t, int r) {
            return DotInput{weights[i].data() + std::size_t(r) * K,
                            x.data() + std::size_t(t) * kSIn + m.in * K};
          },
          0, 0, m.off);
    }
    for (auto* p : keep)
      (void)hipFree(const_cast<std::uint16_t*>(p));
    for (float* p : {proj_ref, proj_got, sink_ref, sink_got, dyn_ref, dyn_got})
      (void)hipFree(p);
    (void)hipFree(const_cast<float*>(dx));
  }
}

void TestSoftcapAndRowmap() {
  constexpr int K = 2304, M = 4099;
  const auto w = RandomBf16(static_cast<std::size_t>(M) * K, 0.2f);
  const auto* dw = Up(w);
  for (const int nb : {1, 8, 64}) {
    const auto x = RandomF32(static_cast<std::size_t>(nb) * K, 1.f);
    const float* dx = Up(x);
    float* ref = Zeros(static_cast<std::size_t>(nb) * M);
    float* got = Zeros(static_cast<std::size_t>(nb) * M);
    kk::Gemm(nullptr, kk::kTBF16, dw, M, K, dx, K, ref, M, nb);
    const auto plain = Down(ref, static_cast<std::size_t>(nb) * M);
    kk::Softcap(nullptr, ref, static_cast<std::int64_t>(nb) * M, 30.f);
    fs::Bf16Gemv g{};
    g.k = K;
    g.x = dx;
    g.ldx = K;
    g.nb = nb;
    g.softcap = 30.f;
    g.m[g.n++] = {.w = dw, .rows = M, .in = 0, .y = got, .ys = M};
    fs::GemvBf16(nullptr, g);
    CheckDots(
        "softcap nb" + std::to_string(nb),
        Down(ref, static_cast<std::size_t>(nb) * M),
        Down(got, static_cast<std::size_t>(nb) * M), nb, M, M, K,
        [&](int t, int r) {
          return DotInput{w.data() + std::size_t(r) * K,
                          x.data() + std::size_t(t) * K};
        },
        0, 30.f);
    // row map: 1,000 sorted rows out of the 4,099
    std::vector<int> map(M);
    std::iota(map.begin(), map.end(), 0);
    std::shuffle(map.begin(), map.end(), g_rng);
    map.resize(1000);
    std::sort(map.begin(), map.end());
    const int* dmap = Up(map);
    float* sub = Zeros(static_cast<std::size_t>(nb) * 1000);
    fs::Bf16Gemv h{};
    h.k = K;
    h.x = dx;
    h.ldx = K;
    h.nb = nb;
    h.m[h.n++] = {
        .w = dw, .rows = 1000, .in = 0, .y = sub, .ys = 1000, .rowmap = dmap};
    fs::GemvBf16(nullptr, h);
    std::vector<float> want(static_cast<std::size_t>(nb) * 1000);
    for (int t = 0; t < nb; ++t)
      for (int r = 0; r < 1000; ++r)
        want[static_cast<std::size_t>(t) * 1000 + r] =
            plain[static_cast<std::size_t>(t) * M + map[r]];
    CheckDots("rowmap nb" + std::to_string(nb), want,
              Down(sub, static_cast<std::size_t>(nb) * 1000), nb, 1000, 1000, K,
              [&](int t, int r) {
                return DotInput{w.data() + std::size_t(map[r]) * K,
                                x.data() + std::size_t(t) * K};
              });
    for (float* p : {ref, got, sub})
      (void)hipFree(p);
    (void)hipFree(const_cast<float*>(dx));
    (void)hipFree(const_cast<int*>(dmap));
  }
  (void)hipFree(const_cast<std::uint16_t*>(dw));
}

void TestMoe() {
  constexpr int E = 128;
  struct Shape {
    int rows, k, gdiv;  // gate/up: K 2304, the token rows; down: K 1152, per
                        // pair. 264 rows per expert (a part block) keep the
                        // 128 experts small.
  };
  for (const Shape sh : {Shape{264, 2304, 8}, Shape{264, 1152, 0}}) {
    const auto w =
        RandomBf16(static_cast<std::size_t>(E) * sh.rows * sh.k, 0.05f);
    const auto scales = RandomF32(E, 1.f);
    const auto* dw = Up(w);
    const auto* dscale = Up(scales);
    for (const int nb : {1, 3, 8, 64}) {
      const int P = 8 * nb;
      std::vector<int> ids(P);
      for (int t = 0; t < nb; ++t) {  // 8 distinct experts per token
        std::vector<int> e(E);
        std::iota(e.begin(), e.end(), 0);
        // a few hot experts shared across tokens, as consecutive rows share
        std::shuffle(e.begin() + 4, e.end(), g_rng);
        for (int j = 0; j < 8; ++j)
          ids[t * 8 + j] = e[(j + t) % 8 < 4 ? (j + t) % 4 : 4 + j];
      }
      const int* dids = Up(ids);
      const int rows_in = sh.gdiv ? nb : P;
      const auto x = RandomF32(static_cast<std::size_t>(rows_in) * sh.k, 1.f);
      const auto* dx = Up(x);
      int* off = Up(std::vector<int>(E + 1, 0));
      int* sorted = Up(std::vector<int>(P, 0));
      fs::MoeGroups mg{};
      mg.sorted = Up(std::vector<int>(P, 0));
      mg.ue = Up(std::vector<int>(E, 0));
      mg.ub = Up(std::vector<int>(E, 0));
      mg.un = Up(std::vector<int>(E, 0));
      mg.nd = Up(std::vector<int>(1, 0));
      for (const bool scaled : {false, true}) {
        const float* sc = scaled ? dscale : nullptr;
        float* ref = Zeros(static_cast<std::size_t>(P) * sh.rows);
        float* got = Zeros(static_cast<std::size_t>(P) * sh.rows);
        fs::RouteBuild(nullptr, dids, P, E, off, sorted);
        kk::MoeGemm(nullptr, kk::kTBF16, dw, sh.rows, sh.k, E, sc, dx, sh.k,
                    sh.gdiv, sorted, off, ref, sh.rows, P);
        fs::MoeRouteGroup(nullptr,
                          ::gufo::hip::moe::ExpertRows(P / 8, E, 8, dids), mg);
        const fs::Bf16MoeGroups bg{mg.sorted, mg.ue, mg.ub, mg.un, mg.nd};
        fs::MoeGemvBf16(nullptr, dw, sh.rows, sh.k, sc, dx, sh.k, sh.gdiv, bg,
                        E, P, got, sh.rows);
        const std::string what = "moe k" + std::to_string(sh.k) + " nb" +
                                 std::to_string(nb) + (scaled ? " scaled" : "");
        CheckDots(
            what, Down(ref, static_cast<std::size_t>(P) * sh.rows),
            Down(got, static_cast<std::size_t>(P) * sh.rows), P, sh.rows,
            sh.rows, sh.k, [&](int t, int r) {
              return DotInput{
                  w.data() + (std::size_t(ids[t]) * sh.rows + r) * sh.k,
                  x.data() + std::size_t(sh.gdiv ? t / sh.gdiv : t) * sh.k,
                  scaled ? scales[ids[t]] : 1.f};
            });
        (void)hipFree(ref);
        (void)hipFree(got);
      }
      for (const int* p :
           {dids, static_cast<const int*>(off), static_cast<const int*>(sorted),
            static_cast<const int*>(mg.sorted), static_cast<const int*>(mg.ue),
            static_cast<const int*>(mg.ub), static_cast<const int*>(mg.un),
            static_cast<const int*>(mg.nd)})
        (void)hipFree(const_cast<int*>(p));
      (void)hipFree(const_cast<float*>(dx));
    }
    (void)hipFree(const_cast<std::uint16_t*>(dw));
    (void)hipFree(const_cast<float*>(dscale));
  }
}

void TestLrLogits() {
  constexpr int rows = 1025, rank = dsp::kRank;
  auto weights = RandomBf16(std::size_t(rank) * rows, 0.1F);
  std::fill_n(weights.begin(), rank, Bf16Bits(0.F));
  const auto bias = RandomF32(rows, 0.5F);
  auto* dw = Up(weights);
  auto* db = Up(bias);
  auto* codes = Up(std::vector<int8_t>(weights.size()));
  auto* scales = Zeros(rows);
  dsp::QuantizeScoreRows(nullptr, dw, rows, codes, scales);
  for (int count : {1, 3, 8}) {
    dsp::LrBatch lanes{.count = count};
    std::vector<std::vector<float>> base(count), latent(count);
    for (int s = 0; s < count; ++s) {
      base[s] = RandomF32(rows, 2.F);
      latent[s] = RandomF32(rank, 1.F);
      lanes.base[s] = Up(base[s]);
      lanes.lat[s] = Up(latent[s]);
      lanes.out[s] = Zeros(rows);
    }
    for (bool quantized : {false, true}) {
      if (quantized)
        dsp::LrLogits8Batch(nullptr, codes, scales, db, lanes, rows);
      else
        dsp::LrLogitsBf16Batch(nullptr, dw, db, lanes, rows);
      for (int s = 0; s < count; ++s) {
        auto result = Down(lanes.out[s], rows);
        for (int r = 0; r < rows; ++r) {
          const auto* weight = weights.data() + std::size_t(r) * rank;
          float scale = 1.F;
          if (quantized) {
            float max_abs = 0.F;
            for (int j = 0; j < rank; ++j)
              max_abs = std::max(max_abs, std::abs(Bf16Value(weight[j])));
            scale = max_abs == 0.F ? 1.F : max_abs / 127.F;
          }
          const float inverse = 1.F / scale;
          float dot = 0;
          for (int j = 0; j < rank; ++j) {
            float w = Bf16Value(weight[j]);
            if (quantized)
              w = std::nearbyint(w * inverse);
            dot = std::fma(w, latent[s][j], dot);
          }
          const float expected = base[s][r] + dot * scale + bias[r];
          if (!(std::abs(result[r] - expected) <=
                1e-5F * (1.F + std::abs(expected)))) {
            std::fprintf(stderr,
                         "rank score Q8=%d stream %d row %d: %.9g vs %.9g\n",
                         quantized, s, r, result[r], expected);
            ++g_failures;
            break;
          }
        }
      }
    }
    for (int s = 0; s < count; ++s) {
      (void)hipFree(const_cast<float*>(lanes.base[s]));
      (void)hipFree(const_cast<float*>(lanes.lat[s]));
      (void)hipFree(lanes.out[s]);
    }
  }
  (void)hipFree(dw);
  (void)hipFree(db);
  (void)hipFree(codes);
  (void)hipFree(scales);
}

void TestMarkovStep() {
  constexpr int rank = dsp::kRank, width = dsp::kEmbd, block = dsp::kBlock;
  const auto embeddings = RandomBf16(3 * rank, 0.4F);
  const auto bias = RandomF32(3 * rank, 0.8F);
  const auto hidden = RandomF32(block * width, 0.8F);
  const auto feature = RandomF32(width, 0.8F);
  auto state = RandomF32(rank, 1.F);
  const auto weights = RandomBf16(3 * rank * dsp::kJoint, 0.015F);
  auto* dw = Up(weights);
  auto* de = Up(embeddings);
  auto* db = Up(bias);
  auto* dh = Up(hidden);
  auto* df = Up(feature);
  auto* ds = Up(state);
  auto* dj = Zeros(4 * rank);
  auto* previous = Up(std::vector<int>{2, 1});
  for (int step = 0; step < 2; ++step) {
    const int row = 1 + 5 * step, prev = 2 - step;
    dsp::MarkovStep(nullptr,
                    {de, dw, db, dh, df, ds, dj, previous + step, row});
    std::vector<float> joint(3 * rank);
    std::vector<float> input(state);
    for (int j = 0; j < rank; ++j)
      input.push_back(Bf16Value(embeddings[prev * rank + j]));
    input.insert(input.end(), hidden.begin() + row * width,
                 hidden.begin() + (row + 1) * width);
    input.insert(input.end(), feature.begin(), feature.end());
    for (int r = 0; r < 3 * rank; ++r) {
      float dot = 0;
      for (int j = 0; j < dsp::kJoint; ++j)
        dot = std::fma(Bf16Value(weights[std::size_t(r) * dsp::kJoint + j]),
                       input[j], dot);
      joint[r] = bias[r] + dot;
    }
    auto actual_state = Down(ds, rank);
    auto actual_latent = Down(dj + 3 * rank, rank);
    for (int j = 0; j < rank; ++j) {
      const float gate = 1.F / (1.F + std::exp(-joint[j]));
      const float candidate = std::tanh(joint[rank + j]);
      state[j] = (1.F - gate) * candidate + gate * state[j];
      const float latent = std::tanh(joint[2 * rank + j]);
      if (!(std::abs(state[j] - actual_state[j]) <= 2e-5F &&
            std::abs(latent - actual_latent[j]) <= 2e-5F)) {
        std::fprintf(stderr,
                     "Markov step %d channel %d: state %.9g vs %.9g, latent "
                     "%.9g vs %.9g\n",
                     step, j, actual_state[j], state[j], actual_latent[j],
                     latent);
        ++g_failures;
      }
    }
  }
  for (void* p :
       std::initializer_list<void*>{dw, de, db, dh, df, ds, dj, previous})
    (void)hipFree(p);
}

// Random MXFP8 experts: codes (no NaN; some zeros, -0 and subnormals) and
// exponents, and their BF16 expansion.
struct Mx {
  std::vector<std::uint8_t> q, e;
  std::vector<std::uint16_t> bf;
};
Mx RandomMx(std::size_t rows, int k) {
  Mx m;
  m.q.resize(rows * k);
  m.e.resize(rows * (k / 32));
  m.bf.resize(rows * k);
  std::uniform_int_distribution<int> code(0, 255), ex(110, 120), pick(0, 63);
  for (auto& e : m.e)
    e = static_cast<std::uint8_t>(ex(g_rng));
  for (std::size_t i = 0; i < m.q.size(); ++i) {
    int c = code(g_rng);
    const int r = pick(g_rng);
    if (r == 0)
      c = 0;
    else if (r == 1)
      c = 0x80;
    else if (r == 2)
      c = (c & 0x87);  // subnormal (or zero)
    if ((c & 0x7F) == 0x7F)
      c ^= 1;
    m.q[i] = static_cast<std::uint8_t>(c);
    const int exponent = (c >> 3) & 15, fraction = c & 7;
    const float value = exponent
                            ? std::ldexp(1.F + fraction / 8.F, exponent - 7)
                            : std::ldexp(float(fraction), -9);
    m.bf[i] =
        Bf16Bits(std::ldexp(c & 128 ? -value : value, int(m.e[i / 32]) - 127));
  }
  return m;
}

void TestMoeMx() {
  constexpr int E = 128;
  for (const auto [rows, k, gdiv] :
       {std::tuple{264, 2304, 8}, std::tuple{264, 1152, 0}}) {
    const Mx mx = RandomMx(static_cast<std::size_t>(E) * rows, k);
    const std::uint16_t* dbf = Up(mx.bf);
    const std::uint8_t* dq = Up(mx.q);
    const std::uint8_t* de = Up(mx.e);
    for (const int nb : {1, 8, 64}) {
      const int P = 8 * nb;
      std::vector<int> ids(P);
      std::uniform_int_distribution<int> pe(0, E - 1);
      for (auto& id : ids)
        id = pe(g_rng);
      const int* dids = Up(ids);
      const auto x =
          RandomF32(static_cast<std::size_t>(gdiv ? nb : P) * k, 1.f);
      const auto* dx = Up(x);
      fs::MoeGroups mg{};
      mg.sorted = Up(std::vector<int>(P, 0));
      mg.ue = Up(std::vector<int>(E, 0));
      mg.ub = Up(std::vector<int>(E, 0));
      mg.un = Up(std::vector<int>(E, 0));
      mg.nd = Up(std::vector<int>(1, 0));
      fs::MoeRouteGroup(nullptr,
                        ::gufo::hip::moe::ExpertRows(P / 8, E, 8, dids), mg);
      const fs::Bf16MoeGroups bg{mg.sorted, mg.ue, mg.ub, mg.un, mg.nd};
      float* ref = Zeros(static_cast<std::size_t>(P) * rows);
      float* got = Zeros(static_cast<std::size_t>(P) * rows);
      fs::MoeGemvBf16(nullptr, dbf, rows, k, nullptr, dx, k, gdiv, bg, E, P,
                      ref, rows);
      fs::MoeGemvBf16(nullptr, dq, rows, k, nullptr, dx, k, gdiv, bg, E, P, got,
                      rows, de);
      const std::string what =
          "moe mxfp8 k" + std::to_string(k) + " nb" + std::to_string(nb);
      CheckDots(what, Down(ref, static_cast<std::size_t>(P) * rows),
                Down(got, static_cast<std::size_t>(P) * rows), P, rows, rows, k,
                [&](int t, int r) {
                  return DotInput{
                      mx.bf.data() + (std::size_t(ids[t]) * rows + r) * k,
                      x.data() + std::size_t(gdiv ? t / gdiv : t) * k};
                });
      (void)hipFree(ref);
      (void)hipFree(got);
      (void)hipFree(const_cast<float*>(dx));
      for (const int* p :
           {dids, static_cast<const int*>(mg.sorted),
            static_cast<const int*>(mg.ue), static_cast<const int*>(mg.ub),
            static_cast<const int*>(mg.un), static_cast<const int*>(mg.nd)})
        (void)hipFree(const_cast<int*>(p));
    }
    (void)hipFree(const_cast<std::uint16_t*>(dbf));
    (void)hipFree(const_cast<std::uint8_t*>(dq));
    (void)hipFree(const_cast<std::uint8_t*>(de));
  }
}

void* Raw(std::size_t bytes) {
  void* p = nullptr;
  Check(hipMalloc(&p, std::max<std::size_t>(bytes, 16)), "malloc");
  return p;
}

void TestWmmaDense(bool quick) {
  struct Case {
    int k, m;
  };
  for (const Case c : {Case{2304, 384}, Case{3072, 2304}, Case{68, 35}}) {
    const auto w = RandomBf16(static_cast<std::size_t>(c.m) * c.k, 0.05f);
    const std::uint16_t* dw = Up(w);
    const int n = quick ? 150 : 333;
    const int ldx = c.k + 8, ldo = c.m + 5;
    const auto x = RandomF32(static_cast<std::size_t>(n) * ldx, 1.f);
    const float* dx = Up(x);
    void* planes = Raw(3ull * n * c.k * 2);
    for (int nt = 1; nt <= 3; ++nt) {
      float* full = Zeros(static_cast<std::size_t>(n) * ldo);
      fs::SplitBf16(nullptr, dx, ldx, n, c.k, nt, planes);
      fs::GemmBf16Wmma(nullptr, dw, c.m, c.k, planes, nt, n, full, ldo);
      const auto got = Down(full, static_cast<std::size_t>(n) * ldo);
      const std::string tag = "wmma dense k" + std::to_string(c.k) + " m" +
                              std::to_string(c.m) + " nt" + std::to_string(nt);
      // The F32 CPU product is the definition. Accumulate the absolute
      // products in F64 for the forward-error bound.
      int bad = 0;
      // shrink toward zero: the error along the result's sign, over the
      // absolute product sum (its mean and spread)
      double bias = 0, bias2 = 0;
      int samples = 0;
      for (int t = 0; t < n; t += 7)
        for (int r = 0; r < c.m; r += 13) {
          float a = 0;
          double s = 0;
          for (int i = 0; i < c.k; ++i) {
            const float weight =
                Bf16Value(w[static_cast<std::size_t>(r) * c.k + i]);
            const float input = x[static_cast<std::size_t>(t) * ldx + i];
            a = std::fma(weight, input, a);
            s += std::fabs(double(weight) * input);
          }
          const float g = got[static_cast<std::size_t>(t) * ldo + r];
          const double bi = (g - a) * (a < 0 ? -1.0 : 1.0) / s;
          bias += bi;
          bias2 += bi * bi;
          ++samples;
          if (!(std::fabs(g - a) <= Bound(nt, c.k, s)) && bad++ < 3)
            std::fprintf(stderr, "%s: token %d row %d: %.9g vs %.9g\n",
                         tag.c_str(), t, r, g, a);
        }
      bias /= samples;
      const double sd = std::sqrt(std::max(0.0, bias2 / samples - bias * bias));
      const double limit =
          std::max(6.0 * sd / std::sqrt(samples), 4.0 * std::ldexp(1.0, -24));
      std::printf(
          "%s: shrink toward zero / abs sum %.3g (sd %.3g, limit %.3g) over "
          "%d samples\n",
          tag.c_str(), bias, sd, limit, samples);
      // an exact split with round-to-nearest sums has no measurable shrink
      if (nt == 3 && std::fabs(bias) > limit) {
        std::fprintf(stderr, "%s: biased sums (%.3g)\n", tag.c_str(), bias);
        ++bad;
      }
      if (bad)
        ++g_failures;
      // Each sub-range and the full launch use the same CPU product.
      for (const auto [a, b] : {std::pair{0, 1}, std::pair{5, 22},
                                std::pair{100, 101}, std::pair{17, n}}) {
        const int m = b - a;
        float* part = Zeros(static_cast<std::size_t>(m) * ldo);
        fs::SplitBf16(nullptr, dx + static_cast<std::size_t>(a) * ldx, ldx, m,
                      c.k, nt, planes);
        fs::GemmBf16Wmma(nullptr, dw, c.m, c.k, planes, nt, m, part, ldo);
        const std::vector<float> want(
            got.begin() + static_cast<std::ptrdiff_t>(a) * ldo,
            got.begin() + static_cast<std::ptrdiff_t>(b) * ldo);
        CheckDots(
            (tag + " tokens " + std::to_string(a) + "-" + std::to_string(b))
                .c_str(),
            want, Down(part, static_cast<std::size_t>(m) * ldo), m, ldo, c.m,
            c.k,
            [&](int t, int r) {
              return DotInput{w.data() + std::size_t(r) * c.k,
                              x.data() + std::size_t(t + a) * ldx};
            },
            nt);
        (void)hipFree(part);
      }
      (void)hipFree(full);
    }
    (void)hipFree(planes);
    (void)hipFree(const_cast<float*>(dx));
    (void)hipFree(const_cast<std::uint16_t*>(dw));
  }
}

// Compare the fused launch and one launch per matrix to their CPU products:
// the engine's five matrices (q, gate, rel, k, v) on three inputs, padded
// output strides, a ragged token count, every term count.
void TestWmmaMulti() {
  constexpr int K = 2304, n = 211;
  const int rows[5] = {3072, 3072, 384, 1024, 1024};
  const int input[5] = {0, 0, 0, 1, 2};
  std::vector<std::vector<std::uint16_t>> weights;
  std::vector<const std::uint16_t*> w;
  for (const int r : rows) {
    weights.push_back(RandomBf16(std::size_t(r) * K, 0.05f));
    w.push_back(Up(weights.back()));
  }
  std::vector<std::vector<float>> inputs;
  std::vector<const float*> x;
  for (int i = 0; i < 3; ++i) {
    inputs.push_back(RandomF32(std::size_t(n) * K, 1.f));
    x.push_back(Up(inputs.back()));
  }
  void* pl[3];
  for (auto& p : pl)
    p = Raw(3ull * n * K * 2);
  for (int nt = 1; nt <= 3; ++nt) {
    for (int i = 0; i < 3; ++i)
      fs::SplitBf16(nullptr, x[i], K, n, K, nt, pl[i]);
    std::vector<float*> one, fused;
    fs::Bf16WmmaMat m[5];
    for (int i = 0; i < 5; ++i) {
      const int ldo = rows[i] + 3;
      one.push_back(Zeros(static_cast<std::size_t>(n) * ldo));
      fused.push_back(Zeros(static_cast<std::size_t>(n) * ldo));
      fs::GemmBf16Wmma(nullptr, w[i], rows[i], K, pl[input[i]], nt, n, one[i],
                       ldo);
      m[i] = {w[i], rows[i], pl[input[i]], fused[i], ldo};
    }
    fs::GemmBf16WmmaMulti(nullptr, m, 5, K, nt, n);
    for (int i = 0; i < 5; ++i) {
      const int ldo = rows[i] + 3;
      const std::size_t c = static_cast<std::size_t>(n) * ldo;
      CheckDots(("wmma multi nt" + std::to_string(nt) + " matrix " +
                 std::to_string(i))
                    .c_str(),
                Down(one[i], c), Down(fused[i], c), n, ldo, rows[i], K,
                [&](int t, int r) {
                  return DotInput{weights[i].data() + std::size_t(r) * K,
                                  inputs[input[i]].data() + std::size_t(t) * K};
                },
                nt);
      (void)hipFree(one[i]);
      (void)hipFree(fused[i]);
    }
  }
  for (auto* p : w)
    (void)hipFree(const_cast<std::uint16_t*>(p));
  for (auto* p : x)
    (void)hipFree(const_cast<float*>(p));
  for (void* p : pl)
    (void)hipFree(p);
}

float SituHost(float g, float u) {
  return 4.F * std::tanh(g / 4.F) / (1.F + std::exp(-g)) *
         (25.F * std::tanh(u / 25.F));
}

void TestWmmaMoe(bool quick) {
  constexpr int kE = 8, K = 2304, FF = 1152;  // experts 0-7 of the 128 slots
  const Mx gu = RandomMx(static_cast<std::size_t>(kE) * 2 * FF, K);
  const Mx dn = RandomMx(static_cast<std::size_t>(kE) * K, FF);
  const void* gq = Up(gu.q);
  const void* ge = Up(gu.e);
  const void* gb = Up(gu.bf);
  const void* dq = Up(dn.q);
  const void* de = Up(dn.e);
  const void* db = Up(dn.bf);
  for (const int n : {5, quick ? 40 : 70}) {
    const int P = 8 * n;
    std::vector<int> ids(P);
    std::vector<float> wt(P);
    std::uniform_real_distribution<float> uw(0.1f, 1.f);
    for (int t = 0; t < n; ++t) {
      std::vector<int> e(kE);
      std::iota(e.begin(), e.end(), 0);
      std::shuffle(e.begin(), e.end(), g_rng);
      for (int j = 0; j < 8; ++j) {
        ids[t * 8 + j] = e[j];
        wt[t * 8 + j] = uw(g_rng);
      }
    }
    const auto x = RandomF32(static_cast<std::size_t>(n) * K, 1.f);
    const float* dx = Up(x);
    const int* dids = Up(ids);
    const float* dwt = Up(wt);
    fs::MoeWs ws{};
    const int max_items = P / 32 + 128 + 8;
    auto ints = [](std::size_t c) { return static_cast<int*>(Raw(c * 4)); };
    ws.goff = ints(129);
    ws.fill = ints(128);
    ws.nitems = ints(1);
    ws.item_e = ints(max_items);
    ws.item_start = ints(max_items);
    ws.item_n = ints(max_items);
    ws.postok = ints(P);
    ws.pair = ints(P);
    ws.posw = static_cast<float*>(Raw(P * 4));
    void* hpl = Raw(3ull * n * K * 2);
    void* apl = Raw(3ull * P * FF * 2);
    for (int nt = 1; nt <= 3; ++nt) {
      std::vector<std::vector<float>> outs;
      for (const auto [tile, mx] :
           {std::pair{32, false}, std::pair{128, false}, std::pair{32, true},
            std::pair{128, true}}) {
        float* ye = Zeros(static_cast<std::size_t>(P) * K);
        fs::MoeRoute(nullptr, ::gufo::hip::moe::ExpertRows(P / 8, kE, 8, dids),
                     dwt, tile, ws);
        fs::SplitBf16(nullptr, dx, K, n, K, nt, hpl);
        const int items = (P + tile - 1) / tile + 128;
        fs::MoeGuBf16Wmma(nullptr, mx ? gq : gb, mx ? ge : nullptr, nullptr,
                          hpl, n, nt, ws, items, tile, apl, P, 4.f, 25.f, 1152,
                          2304,
                          ::gufo::hip::moe::ExpertRows(n, kE, 8, nullptr));
        fs::MoeDownBf16Wmma(nullptr, mx ? dq : db, mx ? de : nullptr, nullptr,
                            apl, P, nt, ws, items, tile, ye, 1152, 2304,
                            ::gufo::hip::moe::ExpertRows(n, kE, 8, nullptr));
        outs.push_back(Down(ye, static_cast<std::size_t>(P) * K));
        (void)hipFree(ye);
      }
      const std::string tag =
          "wmma moe n" + std::to_string(n) + " nt" + std::to_string(nt);
      std::vector<float> partial;
      {
        // Explicit unit expert scales exercise the stored-scale path.
        const float* ones = Up(std::vector<float>(kE, 1.f));
        float* ye = Zeros(static_cast<std::size_t>(P) * K);
        fs::MoeRoute(nullptr, ::gufo::hip::moe::ExpertRows(P / 8, kE, 8, dids),
                     dwt, 32, ws);
        fs::SplitBf16(nullptr, dx, K, n, K, nt, hpl);
        const int items = (P + 31) / 32 + 128;
        fs::MoeGuBf16Wmma(nullptr, gb, nullptr, ones, hpl, n, nt, ws, items, 32,
                          apl, P, 4.f, 25.f, 1152, 2304,
                          ::gufo::hip::moe::ExpertRows(n, kE, 8, nullptr));
        fs::MoeDownBf16Wmma(nullptr, db, nullptr, ones, apl, P, nt, ws, items,
                            32, ye, 1152, 2304,
                            ::gufo::hip::moe::ExpertRows(n, kE, 8, nullptr));
        outs.push_back(Down(ye, static_cast<std::size_t>(P) * K));
        (void)hipFree(ye);
        (void)hipFree(const_cast<float*>(ones));
      }
      {
        // tokens [2, n - 1) as their own ubatch (fresh routing, other sorted
        // positions), scored with the original token and slot.
        const int a = 2, m = n - 3, Pm = 8 * m;
        float* ye = Zeros(static_cast<std::size_t>(Pm) * K);
        fs::MoeRoute(nullptr,
                     ::gufo::hip::moe::ExpertRows(Pm / 8, kE, 8, dids + 8 * a),
                     dwt + 8 * a, 32, ws);
        fs::SplitBf16(nullptr, dx + static_cast<std::size_t>(a) * K, K, m, K,
                      nt, hpl);
        const int items = (Pm + 31) / 32 + 128;
        fs::MoeGuBf16Wmma(nullptr, gb, nullptr, nullptr, hpl, m, nt, ws, items,
                          32, apl, Pm, 4.f, 25.f, 1152, 2304,
                          ::gufo::hip::moe::ExpertRows(m, kE, 8, nullptr));
        fs::MoeDownBf16Wmma(nullptr, db, nullptr, nullptr, apl, Pm, nt, ws,
                            items, 32, ye, 1152, 2304,
                            ::gufo::hip::moe::ExpertRows(m, kE, 8, nullptr));
        partial = Down(ye, static_cast<std::size_t>(Pm) * K);
        (void)hipFree(ye);
      }
      // F32 reference on sampled pairs and all disagreements: w *
      // down(situ(gate, up)).
      int bad = 0;
      double worst = 0;
      for (int pr = 0; pr < P; ++pr) {
        const bool has_partial = pr >= 16 && pr < P - 8;
        const auto different = [&](int r) {
          const auto i = std::size_t(pr) * K + r;
          return !std::isfinite(outs[0][i]) ||
                 std::any_of(
                     outs.begin() + 1, outs.end(),
                     [&](const auto& out) { return out[i] != outs[0][i]; }) ||
                 (has_partial && partial[i - 16 * K] != outs[0][i]);
        };
        std::vector<int> channels;
        for (int r = 0; r < K; ++r)
          if ((pr % (P / 6 + 1) == 0 && r % 97 == 0) || different(r))
            channels.push_back(r);
        if (channels.empty())
          continue;
        const int t = pr / 8, e = ids[pr];
        std::vector<float> act(FF);
        double act_abs = 0;
        for (int j = 0; j < FF; ++j) {
          float g = 0, u = 0;
          const auto at = (std::size_t(e) * 2 * FF + j) * K;
          for (int i = 0; i < K; ++i) {
            const float xi = x[std::size_t(t) * K + i];
            g = std::fma(Bf16Value(gu.bf[at + i]), xi, g);
            u = std::fma(Bf16Value(gu.bf[at + FF * K + i]), xi, u);
          }
          act[j] = SituHost(g, u);
          act_abs += std::fabs(act[j]);
        }
        for (const int r : channels) {
          float a = 0;
          double s = 0;
          for (int j = 0; j < FF; ++j) {
            const float w = Bf16Value(dn.bf[(std::size_t(e) * K + r) * FF + j]);
            a = std::fma(w, act[j], a);
            s += std::abs(double(w) * act[j]);
          }
          a *= wt[pr];
          s *= wt[pr];
          const auto index = std::size_t(pr) * K + r;
          // the gate/up inputs and the activations each carry the split's
          // error (and SITU's slope is below 6): a loose, term-scaled bound
          const double tol =
              (std::ldexp(1.0, -8 * nt) * 16 + 1e-5) * (s + 1e-3 * act_abs);
          const auto check = [&](float g) {
            const double error = std::abs(g - static_cast<float>(a));
            worst = std::max(worst, error);
            if (!(error <= tol) && bad++ < 3)
              std::fprintf(stderr, "%s: pair %d row %d: %.9g vs %.9g\n",
                           tag.c_str(), pr, r, g, a);
          };
          for (const auto& out : outs)
            check(out[index]);
          if (has_partial)
            check(partial[index - 16 * K]);
        }
      }
      std::printf("%s max absolute CPU error %.6g\n", tag.c_str(), worst);
      if (bad)
        ++g_failures;
    }
    for (void* p :
         {static_cast<void*>(ws.goff), static_cast<void*>(ws.fill),
          static_cast<void*>(ws.nitems), static_cast<void*>(ws.item_e),
          static_cast<void*>(ws.item_start), static_cast<void*>(ws.item_n),
          static_cast<void*>(ws.postok), static_cast<void*>(ws.pair),
          static_cast<void*>(ws.posw), hpl, apl,
          static_cast<void*>(const_cast<float*>(dx)),
          static_cast<void*>(const_cast<int*>(dids)),
          static_cast<void*>(const_cast<float*>(dwt))})
      (void)hipFree(p);
  }
  for (const void* p : {gq, ge, gb, dq, de, db})
    (void)hipFree(const_cast<void*>(p));
}

}  // namespace

int main(int argc, char** argv) {
  const bool quick = argc > 1 && std::string(argv[1]) == "--quick";
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::fprintf(stderr, "skip: no GPU\n");
    return 77;
  }
  TestDense(quick);
  TestFused();
  TestSoftcapAndRowmap();
  TestMoe();
  TestLrLogits();
  TestMarkovStep();
  TestMoeMx();
  TestWmmaDense(quick);
  TestWmmaMulti();
  TestWmmaMoe(quick);
  if (g_failures == 0)
    std::puts("inkling2 bf16 test: OK");
  return g_failures == 0 ? 0 : 1;
}
