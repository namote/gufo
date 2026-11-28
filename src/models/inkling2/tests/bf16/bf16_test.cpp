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
#include <vector>

#include "src/models/inkling2/hip/dspark.hpp"
#include "src/models/inkling2/hip/fast.hpp"
#include "src/models/inkling2/hip/fast_bf16.hpp"
#include "src/models/inkling2/hip/kernels.hpp"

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
  if (g_failures == 0)
    std::puts("inkling2 bf16 test: OK");
  return g_failures == 0 ? 0 : 1;
}
