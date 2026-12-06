// Time the native NVFP4 and Q8_0 expert projections for each routed workload.
// Score both projections against host F32 dots with the model's SITU gate and
// per-expert scales. An optional file supplies int32 expert IDs, eight per
// token.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

#include "src/kernels/rocm/moe/group.hpp"
#include "src/kernels/rocm/moe/half_product.hpp"
#include "src/kernels/rocm/moe/low_bit.hpp"
#include "src/kernels/rocm/moe/rows.hpp"

namespace moe = gufo::hip::moe;
namespace {

void Ck(hipError_t e, const char* w) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "%s: %s\n", w, hipGetErrorString(e));
    std::exit(1);
  }
}
template<class T>
T* Up(const std::vector<T>& h) {
  void* p = nullptr;
  Ck(hipMalloc(&p, h.size() * sizeof(T)), "malloc");
  Ck(hipMemcpy(p, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice), "up");
  return static_cast<T*>(p);
}
template<class T>
T* Zero(std::size_t n) {
  void* p = nullptr;
  Ck(hipMalloc(&p, n * sizeof(T)), "malloc");
  Ck(hipMemset(p, 0, n * sizeof(T)), "memset");
  return static_cast<T*>(p);
}

template<class T>
std::vector<T> Read(const T* data, int count) {
  std::vector<T> host(count);
  Ck(hipMemcpy(host.data(), data, count * sizeof(T), hipMemcpyDeviceToHost),
     "CPU reference read");
  return host;
}

float CpuQ8Dot(const uint8_t* w, const _Float16* x, int k) {
  float sum = 0;
  for (int g = 0; g < k / 32; ++g) {
    _Float16 scale;
    std::memcpy(&scale, w + g * 34, 2);
    for (int c = 0; c < 32; ++c)
      sum = std::fma(float(scale) * static_cast<int8_t>(w[g * 34 + 2 + c]),
                     float(x[32 * g + c]), sum);
  }
  return sum;
}

float CpuNvfp4Dot(const uint8_t* w, const _Float16* x, int k) {
  constexpr float magnitude[] = {0, 0.5F, 1, 1.5F, 2, 3, 4, 6};
  float sum = 0;
  for (int j = 0; j < k; ++j) {
    const auto* block = w + (j / 64) * 36;
    const unsigned group = (j % 64) / 16;
    const unsigned scale = block[group];
    const int exponent = (scale >> 3) & 15;
    const float d = scale == 127
                        ? 0.F
                        : std::ldexp(float((scale & 7) + (exponent ? 8 : 0)),
                                     exponent ? exponent - 10 : -9);
    const unsigned byte = block[4 + group * 8 + j % 8];
    const unsigned code = (byte >> (4 * ((j / 8) % 2))) & 15;
    const float value = magnitude[code & 7] * (code >= 8 ? -d : d);
    sum = std::fma(value, float(x[j]), sum);
  }
  return sum;
}

struct CpuErrors {
  double squares = 0, energy = 0, maximum = 0;
  unsigned count = 0;
  void Sample(float got, float want) {
    if (!std::isfinite(got) || !std::isfinite(want)) {
      std::fprintf(stderr, "nonfinite projection CPU %.8g GPU %.8g\n", want,
                   got);
      std::exit(1);
    }
    const double delta = std::abs(double(got) - want);
    maximum = std::max(maximum, delta);
    squares += delta * delta;
    energy += double(want) * want;
    ++count;
  }
  void Print(const char* op, bool check = true) const {
    const double relative = std::sqrt(energy ? squares / energy : squares);
    std::printf(
        "%s vs F32 CPU: %u samples, max-abs %.6g RMS %.6g relative L2 %.6g\n",
        op, count, maximum, std::sqrt(squares / count), relative);
    if (check && relative > 0.003)
      std::exit(1);
  }
};
}  // namespace

int main(int argc, char** argv) {
  const int reps = argc > 1 ? std::atoi(argv[1]) : 10;
  const char* ids_file = argc > 2 ? argv[2] : nullptr;
  constexpr int E = 128, K = 2304, FF = 1152, T = 4096, P = 8 * T, TILE = 128;
  std::mt19937_64 rng(7);
  // weights: gate/up [E][2304 rows][2304/64 blocks of 36 B], down
  // [E][2304][1152/64]
  const std::size_t rb_gu = K / 64 * 36, rb_dn = FF / 64 * 36;
  std::vector<uint8_t> wgu((std::size_t)E * 2 * FF * rb_gu),
      wdn((std::size_t)E * K * rb_dn);
  std::uniform_int_distribution<int> byte(0, 255), sc(0x30, 0x3F);
  auto fill = [&](std::vector<uint8_t>& w) {
    for (std::size_t i = 0; i < w.size(); i += 36) {
      for (int j = 0; j < 4; ++j)
        w[i + j] = (uint8_t)sc(rng);
      for (int j = 4; j < 36; ++j)
        w[i + j] = (uint8_t)byte(rng);
    }
  };
  fill(wgu);
  fill(wdn);
  auto fill_q8 = [&](std::vector<uint8_t>& w) {
    std::uniform_int_distribution<int> dh(0x2000, 0x23FF);
    for (std::size_t i = 0; i < w.size(); i += 34) {
      const int v = dh(rng);
      w[i] = (uint8_t)v;
      w[i + 1] = (uint8_t)(v >> 8);
      for (int j = 2; j < 34; ++j)
        w[i + j] = (uint8_t)byte(rng);
    }
  };
  const std::size_t rq_gu = K / 32 * 34, rq_dn = FF / 32 * 34;
  std::vector<uint8_t> qgu((std::size_t)E * 2 * FF * rq_gu),
      qdn((std::size_t)E * K * rq_dn);
  fill_q8(qgu);
  fill_q8(qdn);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<_Float16> h((std::size_t)T * K);
  for (auto& v : h)
    v = (_Float16)nd(rng);
  // per-expert scales (the epilogue's escale), not all 1
  std::vector<float> esc(E);
  for (int i = 0; i < E; ++i)
    esc[i] = 0.75f + (float)i / 256;
  std::vector<float> wts(P);
  for (auto& v : wts)
    v = 0.0625f + 0.125f * std::uniform_real_distribution<float>(0, 1)(rng);

  // ---- routings: pair i belongs to token i / 8 ----
  // uniform: 8 distinct uniformly random experts per token (the I10/I12 case)
  std::vector<int> uni(P);
  for (int t = 0; t < T; ++t) {
    std::vector<int> e(E);
    for (int i = 0; i < E; ++i)
      e[i] = i;
    std::shuffle(e.begin(), e.end(), rng);
    for (int j = 0; j < 8; ++j)
      uni[t * 8 + j] = e[j];
  }
  // balanced: every expert exactly 256 pairs (two full items, none partial)
  std::vector<int> bal(P);
  for (int i = 0; i < P; ++i)
    bal[i] = i % E;
  // skewed: 8 distinct experts per token drawn by weight exp(z), z ~ N(0, 1)
  // (log-normal popularity, a stand-in for a real prefill's routing:
  // Efraimidis-Spirakis keys u^(1/w), the 8 largest)
  std::vector<int> skew(P);
  {
    std::vector<double> w(E);
    for (auto& v : w)
      v = std::exp((double)nd(rng));
    std::uniform_real_distribution<double> u(0, 1);
    for (int t = 0; t < T; ++t) {
      std::vector<std::pair<double, int>> k(E);
      for (int i = 0; i < E; ++i)
        k[i] = {std::pow(u(rng), 1.0 / w[i]), i};
      std::partial_sort(k.begin(), k.begin() + 8, k.end(),
                        [](auto& a, auto& b) { return a.first > b.first; });
      for (int j = 0; j < 8; ++j)
        skew[t * 8 + j] = k[j].second;
    }
  }
  // per-expert pair counts -> shuffled pair list (experts may repeat inside a
  // token; the kernels index rows by pair, so that is fine)
  auto from_counts = [&](std::vector<int> c) {
    std::vector<int> v;
    for (int e = 0; e < E; ++e)
      for (int i = 0; i < c[e]; ++i)
        v.push_back(e);
    std::shuffle(v.begin(), v.end(), rng);
    return v;
  };
  // edges: the brief's partial sizes, an empty expert, and sizes around the
  // 16-, 32-, 64- and 128-row boundaries; the rest random in [0, 300]
  std::vector<int> edge_cnt(E);
  {
    const int fixed[] = {1,   16,  17,  31,  33,  64,  127, 0,   128, 129, 143,
                         144, 145, 159, 160, 161, 176, 191, 192, 193, 255, 256,
                         257, 288, 289, 320, 383, 384, 385, 2,   15,  32,  48,
                         63,  65,  80,  95,  96,  97,  112, 126, 0};
    const int nf = sizeof fixed / sizeof fixed[0];
    std::uniform_int_distribution<int> r(0, 300);
    int sum = 0;
    for (int e = 0; e < E; ++e) {
      edge_cnt[e] = e < nf ? fixed[e] : r(rng);
      sum += edge_cnt[e];
    }
    // a whole number of tokens: trim the last random expert
    edge_cnt[E - 1] -= sum % 8;
    if (edge_cnt[E - 1] < 0)
      edge_cnt[E - 1] += 8;
  }
  std::vector<int> edges = from_counts(edge_cnt);
  if ((int)edges.size() > P) {
    std::fprintf(stderr, "edge routing: %zu pairs > %d\n", edges.size(), P);
    return 1;
  }
  // small: every expert 0..40 pairs (only partial items, mostly 1-3 live tiles)
  std::vector<int> small_cnt(E);
  {
    std::uniform_int_distribution<int> r(0, 40);
    int sum = 0;
    for (auto& c : small_cnt)
      sum += c = r(rng);
    small_cnt[0] += (8 - sum % 8) % 8;
  }
  std::vector<int> small = from_counts(small_cnt);
  // optional: a recorded routing, raw int32 expert ids (8 per token, at most
  // 32,768 values)
  std::vector<int> rec;
  if (ids_file) {
    FILE* f = std::fopen(ids_file, "rb");
    if (!f) {
      std::fprintf(stderr, "cannot open %s\n", ids_file);
      return 1;
    }
    int v;
    while ((int)rec.size() < P && std::fread(&v, 4, 1, f) == 1)
      rec.push_back(v);
    std::fclose(f);
    rec.resize(rec.size() / 8 * 8);
    for (int v2 : rec)
      if (v2 < 0 || v2 >= E) {
        std::fprintf(stderr, "%s: expert id %d out of range\n", ids_file, v2);
        return 1;
      }
  }

  const uint8_t* dgu = Up(wgu);
  const uint8_t* ddn = Up(wdn);
  const uint8_t* dqgu = Up(qgu);
  const uint8_t* dqdn = Up(qdn);
  const _Float16* dh = Up(h);
  const float* desc = Up(esc);
  int* dids = Zero<int>(P);
  const float* dwts = Up(wts);
  const unsigned max_items = P / TILE + E;
  auto* offsets = Zero<unsigned>(E + 1);
  auto* cursors = Zero<int>(E);
  auto* count = Zero<unsigned>(1);
  auto* expert = Zero<int>(max_items);
  auto* first = Zero<int>(max_items);
  auto* rows = Zero<int>(max_items);
  auto* tokens = Zero<int>(P);
  auto* pairs = Zero<int>(P);
  auto* weights = Zero<float>(P);
  const moe::PackedRows plan{reinterpret_cast<int*>(count),
                             expert,
                             first,
                             rows,
                             tokens,
                             pairs,
                             weights};
  _Float16* act1 = Zero<_Float16>((std::size_t)P * FF);
  float* ye1 = Zero<float>((std::size_t)P * K);
  const std::size_t abytes = (std::size_t)P * FF * 2,
                    ybytes = (std::size_t)P * K * 4;

  hipEvent_t a, b;
  hipEventCreate(&a);
  hipEventCreate(&b);
  auto timeit = [&](const char* name, double flop, auto launch) {
    launch();
    Ck(hipDeviceSynchronize(), name);
    hipEventRecord(a);
    for (int r = 0; r < reps; ++r)
      launch();
    hipEventRecord(b);
    hipEventSynchronize(b);
    float ms = 0;
    hipEventElapsedTime(&ms, a, b);
    ms /= reps;
    std::printf("  %-34s %8.3f ms  %6.2f TFLOPS\n", name, ms, flop / ms / 1e9);
    return ms;
  };
  auto poison = [&](void* x, std::size_t bytes) {
    Ck(hipMemset(x, 0xFF, bytes), "poison");
  };

  constexpr float kSituBeta = 4.F, kSituLinearBeta = 25.F;
  auto run_case = [&](const char* name, const std::vector<int>& ids, bool q8) {
    const int np = (int)ids.size();
    Ck(hipMemcpy(dids, ids.data(), np * 4, hipMemcpyHostToDevice), "ids");
    Ck(moe::BuildBuckets(dids, np, E, TILE, offsets, pairs,
                         {nullptr, expert, first, rows, count, max_items},
                         nullptr, nullptr, nullptr, 0, false, 8, tokens, dwts,
                         weights, cursors),
       "build expert rows");
    Ck(hipDeviceSynchronize(), "route");
    int items = 0;
    Ck(hipMemcpy(&items, count, 4, hipMemcpyDeviceToHost), "items");
    std::vector<int> in(items);
    Ck(hipMemcpy(in.data(), rows, items * 4, hipMemcpyDeviceToHost), "n");
    int c32 = 0, c64 = 0, c127 = 0;
    for (int n : in)
      c32 += n <= 32, c64 += n > 32 && n <= 64, c127 += n > 64 && n < 128;
    std::printf(
        "%s: %d pairs, %d items (%d of 1-32 rows, %d of 33-64, %d of 65-127)\n",
        name, np, items, c32, c64, c127);
    const double fgu = 4.0 * np * K * FF, fdn = 2.0 * np * K * FF;
    for (auto fmt : {moe::LowBit::NVFP4, moe::LowBit::Q8}) {
      if (fmt == moe::LowBit::Q8 && !q8)
        continue;
      const bool nv = fmt == moe::LowBit::NVFP4;
      const char* tag = nv ? "NVFP4" : "Q8_0";
      const auto& gate_weights = nv ? wgu : qgu;
      const auto& down_weights = nv ? wdn : qdn;
      const auto gu_bytes = nv ? rb_gu : rq_gu;
      const auto down_bytes = nv ? rb_dn : rq_dn;
      const auto dot = nv ? CpuNvfp4Dot : CpuQ8Dot;
      char nm[96];
      auto name = [&](const char* what) {
        std::snprintf(nm, sizeof nm, "%s %s", tag, what);
        return nm;
      };
      const moe::Rows gate_rows{.pairs = unsigned(np),
                                .experts = E,
                                .used = 8,
                                .ids_stride = 8,
                                .input_divisor = 8};
      auto down_rows = gate_rows;
      down_rows.input_divisor = 1;
      poison(act1, abytes);
      poison(ye1, ybytes);
      timeit(name("gate/up"), fgu, [&] {
        moe::HalfExperts(nullptr, fmt, true, nv ? dgu : dqgu, desc, dh, act1,
                         plan, gate_rows, max_items, FF, K, kSituBeta,
                         kSituLinearBeta);
      });
      timeit(name("down"), fdn, [&] {
        moe::HalfExperts(nullptr, fmt, false, nv ? ddn : dqdn, desc, act1, ye1,
                         plan, down_rows, max_items, K, FF, 0, 0);
      });
      {
        const auto sorted = Read(pairs, np);
        const auto host_tokens = Read(tokens, np);
        const auto bounds = Read(offsets, E + 1);
        std::vector<bool> seen(np);
        for (int e = 0; e < E; ++e) {
          if (bounds[e] > bounds[e + 1] || bounds[e + 1] > unsigned(np))
            std::exit(1);
          for (unsigned pos = bounds[e]; pos < bounds[e + 1]; ++pos) {
            const int pair = sorted[pos];
            if (pair < 0 || pair >= np || seen[pair] || ids[pair] != e ||
                host_tokens[pos] != pair / 8)
              std::exit(1);
            seen[pair] = true;
          }
        }
        if (bounds.front() != 0 || bounds.back() != np)
          std::exit(1);
        CpuErrors gu, dn;
        for (int pos = 0; pos < np; pos += std::max(1, np / 128)) {
          const int pair = sorted[pos], e = ids[pair], r = pos % FF,
                    c = (37 * pos) % K;
          const auto* bank =
              gate_weights.data() + std::size_t(e) * 2 * FF * gu_bytes;
          const auto* input = h.data() + std::size_t(host_tokens[pos]) * K;
          float gate = dot(bank + r * gu_bytes, input, K) * esc[e];
          float up = dot(bank + (FF + r) * gu_bytes, input, K) * esc[e];
          const auto output = Read(act1 + std::size_t(pos) * FF, FF);
          const float want =
              kSituBeta * std::tanh(gate / kSituBeta) / (1 + std::exp(-gate)) *
              (kSituLinearBeta * std::tanh(up / kSituLinearBeta));
          gu.Sample(float(output[r]), want);
          const float down =
              dot(down_weights.data() + (std::size_t(e) * K + c) * down_bytes,
                  output.data(), FF);
          dn.Sample(Read(ye1 + std::size_t(pair) * K + c, 1)[0],
                    down * esc[e] * wts[pair]);
        }
        gu.Print(name("gate/up"));
        dn.Print(name("down"));
      }
    }
  };
  run_case("uniform", uni, true);
  run_case("balanced", bal, false);
  run_case("skewed", skew, false);
  run_case("edges", edges, true);
  run_case("small", small, true);
  if (!rec.empty())
    run_case(ids_file, rec, false);

  // dense Q8_0 (GemmDense): T tokens as 128-token items
  // of one matrix with partial items (17, 5 and 106 tokens)
  for (int kd : {2304, 3072}) {
    const int M = 2304, items = T / 128 + 2;
    std::vector<uint8_t> wd((std::size_t)M * (kd / 32) * 34);
    fill_q8(wd);
    std::vector<_Float16> x((std::size_t)T * kd);
    for (auto& v : x)
      v = (_Float16)nd(rng);
    std::vector<int> ie(items, 0), is(items), in(items, 128), ni(1, items);
    for (int i = 0; i < items; ++i)
      is[i] = 128 * i;
    is[items - 3] = T - 128, in[items - 3] = 17;
    is[items - 2] = T - 111, in[items - 2] = 5;
    is[items - 1] = T - 106, in[items - 1] = 106;
    auto* dense = Up(wd);
    auto* input = Up(x);
    const moe::HalfItems gi{dense,  input,  Up(ni),  Up(ie),
                            Up(is), Up(in), nullptr, 0};
    float* y = Zero<float>((std::size_t)T * M);
    poison(y, (std::size_t)T * M * 4);
    char name[64];
    std::snprintf(name, sizeof name, "dense Q8 K=%d", kd);
    timeit(name, 2.0 * T * M * kd, [&] {
      moe::IndexedHalfGemm<<<items*((M + 63) / 64), 256>>>(
          gi, moe::DenseRows{y, M}, M, kd, moe::IndexedQ8Weights{});
    });
    CpuErrors scores;
    for (int t = 0; t < T; ++t) {
      const int r = (37 * t) % M;
      scores.Sample(Read(y + std::size_t(t) * M + r, 1)[0],
                    CpuQ8Dot(wd.data() + std::size_t(r) * (kd / 32) * 34,
                             x.data() + std::size_t(t) * kd, kd));
    }
    scores.Print(name, false);
  }
  return 0;
}
