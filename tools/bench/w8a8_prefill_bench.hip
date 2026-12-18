// W8A8 (tiled Q8_1 activation x Q8_0 weight) prefill GEMM: production
// w8a8::Gemm against fixed blocked tiles and the Q8_0 x F16 tile GEMM
// (gemm::LaunchQ8HalfPrefill), per shape, with TOPS and the share of the
// measured WMMA ceiling (int8 57.02 TOPS, FP16 55.34; KNOWHOW hardware table).
//
//   w8a8_prefill_bench TOKENS MxK [MxK ...]
//
// Weights and activations are pseudo-random; every variant's output is
// compared to the production output (bits) and to a double reference on a
// sample of outputs (relative error over the sum of absolute products). The
// reference takes the int8 activations, so `err` hides W8A8's own activation
// quantization error and shows only the F16 route's rounding: it checks the
// kernels, it does not compare the two routes' accuracy.
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "src/kernels/rocm/w8a8/gemm.hpp"
#include "src/kernels/rocm/gemm/q8_half.hpp"
#include "src/kernels/rocm/w8a8/q8_gemm.hpp"

using namespace gufo::hip;

namespace {
constexpr double kCeilingTops = 57.02;
constexpr double kHalfCeilingTops = 55.34;
const __half* g_half = nullptr;  // the activations as F16 (q8half)

void Check(hipError_t e) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "HIP %s\n", hipGetErrorString(e));
    std::exit(1);
  }
}

template<int BM, int BN, int BK, int WM>
void Blocked(const void* w, const void* x, float* y, std::size_t tokens,
             std::size_t m, std::size_t k) {
  const auto launch = BlockedLaunch<BM, BN>::For(tokens, m, k);
  W8A8BlockedWmmaGEMMKernel<BM, BN, BK, WM, 8 / WM>
      <<<launch.grid, 256>>>(launch.raster, w, x, y, tokens, m, k);
  Check(hipGetLastError());
}

struct Variant {
  const char* name;
  void (*run)(const void*, const void*, float*, std::size_t, std::size_t,
              std::size_t);
};

void Production(const void* w, const void* x, float* y, std::size_t tokens,
                std::size_t m, std::size_t k) {
  if (!w8a8::Gemm(w, x, y, tokens, m, k, nullptr))
    std::exit(2);
}

void Q8Half(const void* w, const void*, float* y, std::size_t tokens,
            std::size_t m, std::size_t k) {
  gemm::LaunchQ8HalfPrefill(w, g_half, tokens, m, k, k,
                            gemm::LinearOutput<float>{y, m}, nullptr);
}

const Variant kVariants[] = {
    {"production", Production},
    {"b128x128", Blocked<128, 128, 2, 4>},
    {"b128x64", Blocked<128, 64, 4, 4>},
    {"b64x128", Blocked<64, 128, 4, 2>},
    {"b32x128", Blocked<32, 128, 8, 1>},
    {"q8half", Q8Half},
};

float Half(std::uint16_t h) {
  _Float16 f;
  std::memcpy(&f, &h, 2);
  return static_cast<float>(f);
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s TOKENS MxK...\n", argv[0]);
    return 1;
  }
  const std::size_t tokens = std::strtoul(argv[1], nullptr, 10);
  for (int a = 2; a < argc; ++a) {
    std::size_t m = 0, k = 0;
    if (std::sscanf(argv[a], "%zux%zu", &m, &k) != 2 || k % 32)
      return 1;
    const std::size_t kb = k / 32;
    std::mt19937 g(m * 31 + k);
    std::uniform_int_distribution<int> code(-127, 127);
    std::uniform_real_distribution<float> scale(0.002F, 0.02F);
    std::vector<Q8_0Block> w(m * kb);
    for (auto& b : w) {
      const _Float16 d = static_cast<_Float16>(scale(g));
      std::memcpy(&b.d, &d, 2);
      for (auto& q : b.qs)
        q = static_cast<std::int8_t>(code(g));
    }
    const std::size_t x_bytes = Q8ActTiledBytes(tokens, k);
    std::vector<std::int8_t> x(x_bytes);
    const std::size_t tiles = (tokens + 15) / 16;
    for (std::size_t tt = 0; tt < tiles; ++tt)
      for (std::size_t b = 0; b < kb; ++b) {
        std::int8_t* tile = x.data() + (tt * kb + b) * kQ8ActTileBytes;
        for (int i = 0; i < 512; ++i)
          tile[i] = static_cast<std::int8_t>(code(g));
        auto* s = reinterpret_cast<float*>(tile + kQ8ActScaleOffset);
        for (int t = 0; t < 16; ++t)
          s[t] = 0.01F * scale(g);
      }
    std::vector<_Float16> xh(tokens * k);
    for (std::size_t t = 0; t < tokens; ++t)
      for (std::size_t b = 0; b < kb; ++b) {
        const std::int8_t* tile = x.data() + ((t / 16) * kb + b) * kQ8ActTileBytes;
        const float dxs =
            reinterpret_cast<const float*>(tile + kQ8ActScaleOffset)[t % 16];
        for (int j = 0; j < 32; ++j) {
          const int xi = j < 16 ? tile[(t % 16) * 16 + j]
                                : tile[256 + (t % 16) * 16 + j - 16];
          xh[t * k + b * 32 + j] = static_cast<_Float16>(dxs * xi);
        }
      }
    void* dh;
    Check(hipMalloc(&dh, xh.size() * 2));
    Check(hipMemcpy(dh, xh.data(), xh.size() * 2, hipMemcpyHostToDevice));
    g_half = static_cast<const __half*>(dh);
    void *dw, *dx;
    float* dy;
    Check(hipMalloc(&dw, w.size() * sizeof(Q8_0Block)));
    Check(hipMalloc(&dx, x_bytes));
    Check(hipMalloc(&dy, tokens * m * sizeof(float)));
    Check(hipMemcpy(dw, w.data(), w.size() * sizeof(Q8_0Block),
                    hipMemcpyHostToDevice));
    Check(hipMemcpy(dx, x.data(), x_bytes, hipMemcpyHostToDevice));
    // Reference on a sample of outputs.
    std::vector<std::pair<std::size_t, std::size_t>> sample;
    for (int s = 0; s < 64; ++s)
      sample.emplace_back(g() % tokens, g() % m);
    std::vector<double> ref, mag;
    for (auto [t, r] : sample) {
      double sum = 0, abs_sum = 0;
      for (std::size_t b = 0; b < kb; ++b) {
        const std::int8_t* tile = x.data() + ((t / 16) * kb + b) * kQ8ActTileBytes;
        const float dxs =
            reinterpret_cast<const float*>(tile + kQ8ActScaleOffset)[t % 16];
        std::uint16_t dh;
        std::memcpy(&dh, &w[r * kb + b].d, 2);
        const double dws = Half(dh);
        for (int j = 0; j < 32; ++j) {
          const int xi = j < 16 ? tile[(t % 16) * 16 + j]
                                : tile[256 + (t % 16) * 16 + j - 16];
          const double p = dws * dxs * xi * w[r * kb + b].qs[j];
          sum += p;
          abs_sum += std::fabs(p);
        }
      }
      ref.push_back(sum);
      mag.push_back(abs_sum);
    }
    std::vector<float> base(tokens * m), out(tokens * m);
    const double ops = 2.0 * double(m) * double(k) * double(tokens);
    for (const auto& v : kVariants) {
      hipEvent_t e0, e1;
      Check(hipEventCreate(&e0));
      Check(hipEventCreate(&e1));
      for (int i = 0; i < 3; ++i)
        v.run(dw, dx, dy, tokens, m, k);
      Check(hipDeviceSynchronize());
      const int reps = 20;
      Check(hipEventRecord(e0));
      for (int i = 0; i < reps; ++i)
        v.run(dw, dx, dy, tokens, m, k);
      Check(hipEventRecord(e1));
      Check(hipEventSynchronize(e1));
      float ms = 0;
      Check(hipEventElapsedTime(&ms, e0, e1));
      ms /= reps;
      Check(hipMemcpy(out.data(), dy, out.size() * sizeof(float),
                      hipMemcpyDeviceToHost));
      if (&v == &kVariants[0])
        base = out;
      const bool same =
          std::memcmp(base.data(), out.data(), out.size() * sizeof(float)) == 0;
      double worst = 0;
      for (std::size_t s = 0; s < sample.size(); ++s) {
        const auto [t, r] = sample[s];
        worst = std::fmax(worst, std::fabs(out[t * m + r] - ref[s]) / mag[s]);
      }
      const double tops = ops / (ms * 1e-3) / 1e12;
      const double ceiling = v.run == Q8Half ? kHalfCeilingTops : kCeilingTops;
      std::printf(
          "tokens %zu m %zu k %zu %-10s %9.1f us %6.2f TOPS %5.1f %% of "
          "ceiling  %s  err %.2e\n",
          tokens, m, k, v.name, ms * 1e3, tops, 100 * tops / ceiling,
          same ? "bits=prod" : "bits!=prod", worst);
      Check(hipEventDestroy(e0));
      Check(hipEventDestroy(e1));
    }
    Check(hipFree(dw));
    Check(hipFree(dx));
    Check(hipFree(dy));
    Check(hipFree(dh));
  }
  return 0;
}
