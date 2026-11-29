// The exact BF16 kernels (hip/fast_bf16.hpp) against the generic kernels
// (hip/kernels.hpp), byte for byte, on random data (GPU, no model file).
//
//   inkling2_bf16_test [--quick]
//
// 1. GemvBf16 of one matrix = kk::Gemm, for K 1152 / 2304 / 3072 / 9216,
//    odd and even row counts and 1 to 2,048 tokens (token groups), with
//    strided inputs and outputs.
// 2. A fused launch (the decode projection: five matrices of two inputs plus
//    the sink and conv-tap rows, each with its own output stride) = one
//    kk::Gemm per matrix.
// 3. Softcap = kk::Gemm then kk::Softcap; a row map = kk::Gemm of the whole
//    matrix, rows picked.
// 4. MoeGemvBf16 (MoeRouteGroup) = kk::MoeGemm (RouteBuild), gate/up
//    (gather 8) and down (per pair) shapes, with and without expert scales,
//    1 to 64 tokens.
// 5. The drafter's BF16 Markov logits (dsp::LrLogitsBf16Batch) against a host
//    FP64 reference (relative 1e-5: the drafter's arithmetic is free).
// 6. MoeGemvBf16 on MXFP8 experts = the same kernel on their BF16 expansion
//    (mxfp8.hpp), byte for byte, codes with subnormals, zeros and -0.
// 7. The BF16 WMMA prefill (hip/prefill_bf16.hpp), for 1, 2 and 3 terms:
//    the dense GEMM against an FP64 reference (bound 2^(-8 terms) of the
//    absolute product sum, plus F32 accumulation), and width independence:
//    every token of a sub-range launch equals the full launch bit for bit.
// 8. The WMMA experts (MoeRoute + gate/up + down): MXFP8 = BF16 expansion
//    bit for bit, 32- and 128-pair tiles bit for bit, a sub-range of the
//    tokens as its own ubatch bit for bit, and the pair rows
//    against an FP64 reference of SITU and both projections.
// The inputs are full F32 values (not BF16-exact), so any rounding of the
// activations shows. Exit 0 on success, 1 on a mismatch, 77 without a GPU.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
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
#include "src/models/inkling2/mxfp8.hpp"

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

/// Rows [0, rows) of tokens [0, nb) of two [nb][stride] outputs, compared bit
/// for bit.
void Same(const char* what, const std::vector<float>& a,
          const std::vector<float>& b, int nb, int stride, int rows) {
  for (int t = 0; t < nb; ++t)
    for (int r = 0; r < rows; ++r) {
      const std::size_t i = static_cast<std::size_t>(t) * stride + r;
      if (std::memcmp(&a[i], &b[i], 4) != 0) {
        std::fprintf(stderr, "%s: token %d row %d: %.9g vs %.9g\n", what, t, r,
                     a[i], b[i]);
        ++g_failures;
        return;
      }
    }
}

void TestDense(bool quick) {
  struct Case {
    int k, m;
  };
  const Case cases[] = {{2304, 3072}, {2304, 1025}, {3072, 2304},
                        {1152, 2304}, {9216, 2304}, {2304, 24}};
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
      Same(what.c_str(), Down(ref, static_cast<std::size_t>(nb) * ldo),
           Down(got, static_cast<std::size_t>(nb) * ldo), nb, ldo, c.m);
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
    for (int i = 0; i < 8; ++i) {
      const auto& m = ms[i];
      const std::uint16_t* dw =
          Up(RandomBf16(static_cast<std::size_t>(m.rows) * K, 0.05f));
      keep.push_back(dw);
      float* ref = (i < 5 ? proj_ref : i == 5 ? sink_ref : dyn_ref) + m.off;
      float* got = (i < 5 ? proj_got : i == 5 ? sink_got : dyn_got) + m.off;
      kk::Gemm(nullptr, kk::kTBF16, dw, m.rows, K, dx + m.in * K, kSIn, ref,
               m.ys, nb);
      g.m[g.n++] = {.w = dw, .rows = m.rows, .in = m.in, .y = got, .ys = m.ys};
    }
    fs::GemvBf16(nullptr, g);
    const std::string w = "fused nb" + std::to_string(nb);
    Same((w + " proj").c_str(),
         Down(proj_ref, static_cast<std::size_t>(nb) * kSProj),
         Down(proj_got, static_cast<std::size_t>(nb) * kSProj), nb, kSProj,
         8576);
    Same((w + " sink").c_str(),
         Down(sink_ref, static_cast<std::size_t>(nb) * 24),
         Down(sink_got, static_cast<std::size_t>(nb) * 24), nb, 24, 24);
    Same((w + " taps").c_str(),
         Down(dyn_ref, static_cast<std::size_t>(nb) * 64),
         Down(dyn_got, static_cast<std::size_t>(nb) * 64), nb, 64, 64);
    for (auto* p : keep)
      (void)hipFree(const_cast<std::uint16_t*>(p));
    for (float* p : {proj_ref, proj_got, sink_ref, sink_got, dyn_ref, dyn_got})
      (void)hipFree(p);
    (void)hipFree(const_cast<float*>(dx));
  }
}

void TestSoftcapAndRowmap() {
  constexpr int K = 2304, M = 4099;
  const std::uint16_t* dw =
      Up(RandomBf16(static_cast<std::size_t>(M) * K, 0.2f));
  for (const int nb : {1, 8, 64}) {
    const float* dx = Up(RandomF32(static_cast<std::size_t>(nb) * K, 1.f));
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
    Same(("softcap nb" + std::to_string(nb)).c_str(),
         Down(ref, static_cast<std::size_t>(nb) * M),
         Down(got, static_cast<std::size_t>(nb) * M), nb, M, M);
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
    Same(("rowmap nb" + std::to_string(nb)).c_str(), want,
         Down(sub, static_cast<std::size_t>(nb) * 1000), nb, 1000, 1000);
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
    const std::uint16_t* dw =
        Up(RandomBf16(static_cast<std::size_t>(E) * sh.rows * sh.k, 0.05f));
    const float* dscale = Up(RandomF32(E, 1.f));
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
      const float* dx =
          Up(RandomF32(static_cast<std::size_t>(rows_in) * sh.k, 1.f));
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
        fs::MoeRouteGroup(nullptr, dids, P, mg);
        const fs::Bf16MoeGroups bg{mg.sorted, mg.ue, mg.ub, mg.un, mg.nd};
        fs::MoeGemvBf16(nullptr, dw, sh.rows, sh.k, sc, dx, sh.k, sh.gdiv, bg,
                        std::min(E, P), got, sh.rows);
        const std::string what = "moe k" + std::to_string(sh.k) + " nb" +
                                 std::to_string(nb) + (scaled ? " scaled" : "");
        Same(what.c_str(), Down(ref, static_cast<std::size_t>(P) * sh.rows),
             Down(got, static_cast<std::size_t>(P) * sh.rows), P, sh.rows,
             sh.rows);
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
  constexpr int R = 1024, kRank = dsp::kRank;
  const auto pt = RandomBf16(static_cast<std::size_t>(kRank) * R, 0.1f);
  const auto cb = RandomF32(R, 0.5f);
  const std::uint16_t* dpt = Up(pt);
  const float* dcb = Up(cb);
  for (const int count : {1, 3, 8}) {
    dsp::LrBatch b{};
    b.count = count;
    std::vector<std::vector<float>> base(count), lat(count);
    std::vector<float*> outs;
    for (int s = 0; s < count; ++s) {
      base[s] = RandomF32(R, 2.f);
      lat[s] = RandomF32(kRank, 1.f);
      b.base[s] = Up(base[s]);
      b.lat[s] = Up(lat[s]);
      b.out[s] = Zeros(R);
      outs.push_back(b.out[s]);
    }
    dsp::LrLogitsBf16Batch(nullptr, dpt, dcb, b, R);
    for (int s = 0; s < count; ++s) {
      const auto got = Down(outs[s], R);
      for (int r = 0; r < R; ++r) {
        double a = 0;
        for (int j = 0; j < kRank; ++j)
          a += static_cast<double>(
                   Bf16Value(pt[static_cast<std::size_t>(j) * R + r])) *
               lat[s][j];
        const double want = base[s][r] + a + cb[r];
        if (std::fabs(got[r] - want) > 1e-5 * (1.0 + std::fabs(want))) {
          std::fprintf(stderr, "lr logits session %d row %d: %.9g vs %.9g\n", s,
                       r, got[r], want);
          ++g_failures;
          break;
        }
      }
      (void)hipFree(const_cast<float*>(b.base[s]));
      (void)hipFree(const_cast<float*>(b.lat[s]));
      (void)hipFree(outs[s]);
    }
  }
  (void)hipFree(const_cast<std::uint16_t*>(dpt));
  (void)hipFree(const_cast<float*>(dcb));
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
    m.bf[i] = static_cast<std::uint16_t>(gufo::models::inkling2::Mx8Bf16(
        m.q[i], m.e[(i / k) * (k / 32) + (i % k) / 32]));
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
      const float* dx =
          Up(RandomF32(static_cast<std::size_t>(gdiv ? nb : P) * k, 1.f));
      fs::MoeGroups mg{};
      mg.sorted = Up(std::vector<int>(P, 0));
      mg.ue = Up(std::vector<int>(E, 0));
      mg.ub = Up(std::vector<int>(E, 0));
      mg.un = Up(std::vector<int>(E, 0));
      mg.nd = Up(std::vector<int>(1, 0));
      fs::MoeRouteGroup(nullptr, dids, P, mg);
      const fs::Bf16MoeGroups bg{mg.sorted, mg.ue, mg.ub, mg.un, mg.nd};
      float* ref = Zeros(static_cast<std::size_t>(P) * rows);
      float* got = Zeros(static_cast<std::size_t>(P) * rows);
      fs::MoeGemvBf16(nullptr, dbf, rows, k, nullptr, dx, k, gdiv, bg,
                      std::min(E, P), ref, rows);
      fs::MoeGemvBf16(nullptr, dq, rows, k, nullptr, dx, k, gdiv, bg,
                      std::min(E, P), got, rows, de);
      const std::string what =
          "moe mxfp8 k" + std::to_string(k) + " nb" + std::to_string(nb);
      Same(what.c_str(), Down(ref, static_cast<std::size_t>(P) * rows),
           Down(got, static_cast<std::size_t>(P) * rows), P, rows, rows);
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

// Error bound of an nt-term product sum: the split's relative error (2^-8
// per dropped term) plus F32 accumulation over k products.
double Bound(int nt, int k, double abs_sum) {
  return (std::ldexp(1.0, -8 * nt) + 4.0 * k * std::ldexp(1.0, -24)) * abs_sum +
         1e-30;
}

void TestWmmaDense(bool quick) {
  struct Case {
    int k, m;
  };
  for (const Case c : {Case{2304, 384}, Case{3072, 2304}}) {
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
      // FP64 reference on a sample of tokens and rows
      int bad = 0;
      // shrink toward zero: the error along the result's sign, over the
      // absolute product sum (its mean and spread)
      double bias = 0, bias2 = 0;
      int samples = 0;
      for (int t = 0; t < n; t += 7)
        for (int r = 0; r < c.m; r += 13) {
          double a = 0, s = 0;
          for (int i = 0; i < c.k; ++i) {
            const double p = static_cast<double>(Bf16Value(
                                 w[static_cast<std::size_t>(r) * c.k + i])) *
                             x[static_cast<std::size_t>(t) * ldx + i];
            a += p;
            s += std::fabs(p);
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
      // width independence: sub-ranges (1 token, a ragged tile, a long one)
      // give the full launch's bits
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
        Same((tag + " tokens " + std::to_string(a) + "-" + std::to_string(b))
                 .c_str(),
             want, Down(part, static_cast<std::size_t>(m) * ldo), m, ldo, c.m);
        (void)hipFree(part);
      }
      (void)hipFree(full);
    }
    (void)hipFree(planes);
    (void)hipFree(const_cast<float*>(dx));
    (void)hipFree(const_cast<std::uint16_t*>(dw));
  }
}

// The fused launch (GemmBf16WmmaMulti) = one launch per matrix, bit for bit:
// the engine's five matrices (q, gate, rel, k, v) on three inputs, padded
// output strides, a ragged token count, every term count.
void TestWmmaMulti() {
  constexpr int K = 2304, n = 211;
  const int rows[5] = {3072, 3072, 384, 1024, 1024};
  const int input[5] = {0, 0, 0, 1, 2};
  std::vector<const std::uint16_t*> w;
  for (const int r : rows)
    w.push_back(Up(RandomBf16(static_cast<std::size_t>(r) * K, 0.05f)));
  std::vector<const float*> x;
  for (int i = 0; i < 3; ++i)
    x.push_back(Up(RandomF32(static_cast<std::size_t>(n) * K, 1.f)));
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
      Same(("wmma multi nt" + std::to_string(nt) + " matrix " +
            std::to_string(i))
               .c_str(),
           Down(one[i], c), Down(fused[i], c), n, ldo, rows[i]);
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

double SituHost(double g, double u) {
  return 4.0 * std::tanh(g / 4.0) * (1.0 / (1.0 + std::exp(-g))) *
         (25.0 * std::tanh(u / 25.0));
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
    ws.cnt = ints(128);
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
        fs::MoeRoute(nullptr, dids, dwt, P, tile, ws);
        fs::SplitBf16(nullptr, dx, K, n, K, nt, hpl);
        const int items = (P + tile - 1) / tile + 128;
        fs::MoeGuBf16Wmma(nullptr, mx ? gq : gb, mx ? ge : nullptr, nullptr,
                          hpl, n, nt, ws, items, tile, apl, P, 4.f, 25.f);
        fs::MoeDownBf16Wmma(nullptr, mx ? dq : db, mx ? de : nullptr, nullptr,
                            apl, P, nt, ws, items, tile, ye);
        outs.push_back(Down(ye, static_cast<std::size_t>(P) * K));
        (void)hipFree(ye);
      }
      const std::string tag =
          "wmma moe n" + std::to_string(n) + " nt" + std::to_string(nt);
      Same((tag + " tile 128 = 32").c_str(), outs[0], outs[1], P, K, K);
      Same((tag + " mxfp8 = bf16").c_str(), outs[0], outs[2], P, K, K);
      Same((tag + " mxfp8 tile 128").c_str(), outs[0], outs[3], P, K, K);
      {
        // the per-expert scale path: a scale of 1 gives the same bits
        const float* ones = Up(std::vector<float>(kE, 1.f));
        float* ye = Zeros(static_cast<std::size_t>(P) * K);
        fs::MoeRoute(nullptr, dids, dwt, P, 32, ws);
        fs::SplitBf16(nullptr, dx, K, n, K, nt, hpl);
        const int items = (P + 31) / 32 + 128;
        fs::MoeGuBf16Wmma(nullptr, gb, nullptr, ones, hpl, n, nt, ws, items, 32,
                          apl, P, 4.f, 25.f);
        fs::MoeDownBf16Wmma(nullptr, db, nullptr, ones, apl, P, nt, ws, items,
                            32, ye);
        Same((tag + " unit scale").c_str(), outs[0],
             Down(ye, static_cast<std::size_t>(P) * K), P, K, K);
        (void)hipFree(ye);
        (void)hipFree(const_cast<float*>(ones));
      }
      {
        // tokens [2, n - 1) as their own ubatch (fresh routing, other sorted
        // positions): each pair row equals the full ubatch's
        const int a = 2, m = n - 3, Pm = 8 * m;
        float* ye = Zeros(static_cast<std::size_t>(Pm) * K);
        fs::MoeRoute(nullptr, dids + 8 * a, dwt + 8 * a, Pm, 32, ws);
        fs::SplitBf16(nullptr, dx + static_cast<std::size_t>(a) * K, K, m, K,
                      nt, hpl);
        const int items = (Pm + 31) / 32 + 128;
        fs::MoeGuBf16Wmma(nullptr, gb, nullptr, nullptr, hpl, m, nt, ws, items,
                          32, apl, Pm, 4.f, 25.f);
        fs::MoeDownBf16Wmma(nullptr, db, nullptr, nullptr, apl, Pm, nt, ws,
                            items, 32, ye);
        const std::vector<float> want(
            outs[0].begin() + static_cast<std::ptrdiff_t>(8 * a) * K,
            outs[0].begin() + static_cast<std::ptrdiff_t>(8 * (a + m)) * K);
        Same((tag + " sub-ubatch").c_str(), want,
             Down(ye, static_cast<std::size_t>(Pm) * K), Pm, K, K);
        (void)hipFree(ye);
      }
      // FP64 reference of a few pairs: w * down(situ(gate, up))
      int bad = 0;
      for (int pr = 0; pr < P; pr += P / 6 + 1) {
        const int t = pr / 8, e = ids[pr];
        std::vector<double> act(FF);
        double act_abs = 0;
        for (int j = 0; j < FF; ++j) {
          double g = 0, u = 0;
          for (int i = 0; i < K; ++i) {
            const double xi = x[static_cast<std::size_t>(t) * K + i];
            g +=
                Bf16Value(
                    gu.bf[(static_cast<std::size_t>(e) * 2 * FF + j) * K + i]) *
                xi;
            u += Bf16Value(
                     gu.bf[(static_cast<std::size_t>(e) * 2 * FF + FF + j) * K +
                           i]) *
                 xi;
          }
          act[j] = SituHost(g, u);
          act_abs += std::fabs(act[j]);
        }
        for (int r = 0; r < K; r += 97) {
          double a = 0, s = 0;
          for (int j = 0; j < FF; ++j) {
            const double p =
                Bf16Value(
                    dn.bf[(static_cast<std::size_t>(e) * K + r) * FF + j]) *
                act[j];
            a += p;
            s += std::fabs(p);
          }
          a *= wt[pr];
          s *= wt[pr];
          const float g = outs[0][static_cast<std::size_t>(pr) * K + r];
          // the gate/up inputs and the activations each carry the split's
          // error (and SITU's slope is below 6): a loose, term-scaled bound
          const double tol =
              (std::ldexp(1.0, -8 * nt) * 16 + 1e-5) * (s + 1e-3 * act_abs);
          if (!(std::fabs(g - a) <= tol) && bad++ < 3)
            std::fprintf(stderr, "%s: pair %d row %d: %.9g vs %.9g\n",
                         tag.c_str(), pr, r, g, a);
        }
      }
      if (bad)
        ++g_failures;
    }
    for (void* p :
         {static_cast<void*>(ws.cnt), static_cast<void*>(ws.goff),
          static_cast<void*>(ws.fill), static_cast<void*>(ws.nitems),
          static_cast<void*>(ws.item_e), static_cast<void*>(ws.item_start),
          static_cast<void*>(ws.item_n), static_cast<void*>(ws.postok),
          static_cast<void*>(ws.pair), static_cast<void*>(ws.posw), hpl, apl,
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
  TestMoeMx();
  TestWmmaDense(quick);
  TestWmmaMulti();
  TestWmmaMoe(quick);
  if (g_failures == 0)
    std::puts("inkling2 bf16 test: OK");
  return g_failures == 0 ? 0 : 1;
}
