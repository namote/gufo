// Times the dense F16 prefill projections on synthetic weights
// (diagnostic): the Q8_0 2560 x 6144 output projection, the 2560 x 640
// shared-expert down projection, the fused SSM projection (16384 x 2560 with
// its convolution), the stacked attention projection (13312 x 2560 with norms
// and RoPE), the F16 router (513 x 2560), recurrent gates (96 x 2560) and
// HC down (320 x 10240).
//
// dense_gemm_bench [tokens] [reps]
//
// Each line prints the median launch time, TFLOPS and an FNV-1a hash of the
// output, so launch-order changes can be checked for identical results.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/kernels/rocm/gemm/hipblaslt.hpp"
#include "src/kernels/rocm/gemm/prefill_fp16.hpp"
#include "src/models/qwen4exp/cpu_ops.hpp"
#include "src/models/qwen4exp/kernels/rocm/kernels.hpp"
#include "tests/core/dense_reference.hpp"

namespace {
// The stream's F16 split-K scratch, as the executor holds one per lane.
float* F16SplitPartials() {
  static float* const partials = [] {
    float* p = nullptr;
    if (hipMalloc(&p, gufo::hip::kF16SplitPartialFloats * sizeof(float)) !=
        hipSuccess)
      throw std::runtime_error("F16 split-K scratch allocation failed");
    return p;
  }();
  return partials;
}

namespace q = gufo::models::qwen4exp::rocm;

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess)
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(error));
}

std::uint32_t Next(std::uint32_t* state) {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}

template<typename T>
T* Upload(const std::vector<T>& host) {
  void* p = nullptr;
  CheckHip(hipMalloc(&p, host.size() * sizeof(T)), "hipMalloc");
  CheckHip(
      hipMemcpy(p, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice),
      "hipMemcpy");
  return static_cast<T*>(p);
}

void* Zeros(std::size_t bytes) {
  void* p = nullptr;
  CheckHip(hipMalloc(&p, bytes), "hipMalloc");
  CheckHip(hipMemset(p, 0, bytes), "hipMemset");
  return p;
}

// Q8_0 rows: per 32 codes a F16 scale near 1/256 and random codes.
std::vector<std::uint8_t> Q8Weights(std::size_t rows, std::size_t k,
                                    std::uint32_t seed) {
  const std::size_t blocks = rows * (k / 32);
  std::vector<std::uint8_t> w(blocks * 34);
  for (std::size_t b = 0; b < blocks; ++b) {
    const __half d = __float2half(
        (1.0F + static_cast<float>(Next(&seed) % 64) / 64.0F) / 256.0F);
    std::memcpy(&w[b * 34], &d, 2);
    for (int i = 0; i < 32; ++i)
      w[b * 34 + 2 + i] = static_cast<std::uint8_t>(Next(&seed));
  }
  return w;
}

std::vector<__half> Activations(std::size_t count, std::uint32_t seed) {
  std::vector<__half> x(count);
  for (auto& v : x)
    v = __float2half(
        static_cast<float>(static_cast<int>(Next(&seed) % 2001) - 1000) /
        1000.0F);
  return x;
}

std::uint64_t Hash(const void* device, std::size_t bytes) {
  std::vector<std::uint8_t> host(bytes);
  CheckHip(hipMemcpy(host.data(), device, bytes, hipMemcpyDeviceToHost),
           "hipMemcpy");
  std::uint64_t h = 1469598103934665603ULL;
  for (std::uint8_t c : host)
    h = (h ^ c) * 1099511628211ULL;
  return h;
}

double MedianMs(const std::function<void()>& launch, int reps) {
  hipEvent_t start;
  hipEvent_t stop;
  CheckHip(hipEventCreate(&start), "hipEventCreate");
  CheckHip(hipEventCreate(&stop), "hipEventCreate");
  for (int i = 0; i < 2; ++i)
    launch();
  std::vector<float> ms(reps);
  for (int i = 0; i < reps; ++i) {
    CheckHip(hipEventRecord(start, nullptr), "hipEventRecord");
    launch();
    CheckHip(hipEventRecord(stop, nullptr), "hipEventRecord");
    CheckHip(hipEventSynchronize(stop), "hipEventSynchronize");
    CheckHip(hipEventElapsedTime(&ms[i], start, stop), "hipEventElapsedTime");
  }
  std::sort(ms.begin(), ms.end());
  return ms[reps / 2];
}

}  // namespace

int main(int argc, char** argv) try {
  const std::uint32_t tokens = argc > 1 ? std::atoi(argv[1]) : 4096;
  const int reps = argc > 2 ? std::atoi(argv[2]) : 10;
  const auto report = [&](const char* name, double ms, double flops,
                          std::uint64_t hash) {
    std::printf("%-5s tokens %u  %8.3f ms  %6.2f TFLOPS  hash %016llx\n", name,
                tokens, ms, flops / ms / 1e9,
                static_cast<unsigned long long>(hash));
  };

  // Output projection: [tokens][6144] -> [tokens][2560].
  {
    constexpr std::size_t m = 2560;
    constexpr std::size_t k = 6144;
    const auto weights = Q8Weights(m, k, 11U);
    const auto activations = Activations(tokens * k, 12U);
    auto* w = Upload(weights);
    auto* x = Upload(activations);
    auto* y = static_cast<float*>(Zeros(tokens * m * sizeof(float)));
    const double ms = MedianMs(
        [&] {
          if (!q::DenseF16Gemm(w, x, y, tokens, m, k, nullptr))
            throw std::runtime_error("DenseF16Gemm");
        },
        reps);
    report("out", ms, 2.0 * tokens * m * k,
           Hash(y, tokens * m * sizeof(float)));
    if (tokens >= 1024) {
      constexpr auto stride = k + 32;
      auto* padded =
          static_cast<__half*>(Zeros(tokens * stride * sizeof(__half)));
      CheckHip(
          hipMemcpy2D(padded, stride * sizeof(__half), x, k * sizeof(__half),
                      k * sizeof(__half), tokens, hipMemcpyDeviceToDevice),
          "padded activation");
      std::vector<float> plain(tokens * m), strided(plain.size());
      CheckHip(hipMemcpy(plain.data(), y, plain.size() * sizeof(float),
                         hipMemcpyDeviceToHost),
               "plain output");
      CheckHip(hipMemset(y, 0xff, plain.size() * sizeof(float)),
               "poison strided output");
      const double padded_ms = MedianMs(
          [&] {
            if (!q::DenseF16Gemm(w, padded, y, tokens, m, k, nullptr, stride))
              throw std::runtime_error("strided DenseF16Gemm");
          },
          reps);
      const auto actual = Hash(y, tokens * m * sizeof(float));
      CheckHip(hipMemcpy(strided.data(), y, strided.size() * sizeof(float),
                         hipMemcpyDeviceToHost),
               "strided output");
      gufo::models::qwen4exp::TensorRef matrix{};
      matrix.data = weights.data();
      matrix.type = gufo::core::GgmlType::kQ8_0;
      matrix.cols = k;
      matrix.rows = m;
      std::vector<float> row(k);
      double err = 0, energy = 0;
      for (std::size_t t = 0; t < tokens; ++t) {
        std::transform(activations.begin() + t * k,
                       activations.begin() + (t + 1) * k, row.begin(),
                       [](__half v) { return __half2float(v); });
        for (std::size_t j = 0; j < m; ++j) {
          const auto slot = t * m + j;
          if (!std::isfinite(plain[slot]) || !std::isfinite(strided[slot]))
            throw std::runtime_error("nonfinite dense output");
          if (t && j != t % m && plain[slot] == strided[slot])
            continue;
          const double ref =
              gufo::models::qwen4exp::cpu::DotRow(matrix, 0, j, row);
          energy += ref * ref;
          err += std::max(std::pow(plain[slot] - ref, 2),
                          std::pow(strided[slot] - ref, 2));
        }
      }
      const double relative = std::sqrt(err / energy);
      std::printf("out/out-padded CPU relative L2 %.6g\n", relative);
      if (!(relative < 1e-2))
        throw std::runtime_error("dense projection exceeds CPU bound");
      report("out-padded", padded_ms, 2.0 * tokens * m * k, actual);
      CheckHip(hipFree(padded), "hipFree");
    }
    CheckHip(hipFree(w), "hipFree");
    CheckHip(hipFree(x), "hipFree");
    CheckHip(hipFree(y), "hipFree");
  }

  // Shared-expert down projection: [tokens][640] -> [tokens][2560].
  {
    constexpr std::size_t m = 2560;
    constexpr std::size_t k = 640;
    auto* w = Upload(Q8Weights(m, k, 41U));
    auto* x = Upload(Activations(tokens * k, 42U));
    auto* y = static_cast<float*>(Zeros(tokens * m * sizeof(float)));
    const double ms = MedianMs(
        [&] {
          if (!q::DenseF16Gemm(w, x, y, tokens, m, k, nullptr))
            throw std::runtime_error("DenseF16Gemm");
        },
        reps);
    report("down", ms, 2.0 * tokens * m * k,
           Hash(y, tokens * m * sizeof(float)));
    CheckHip(hipFree(w), "hipFree");
    CheckHip(hipFree(x), "hipFree");
    CheckHip(hipFree(y), "hipFree");
  }

  // F16 router, recurrent gates and the deep-K HC down (unquantized
  // weights).
  struct F16Shape {
    std::size_t m, k;
    const char* name;
  };
  for (const auto& [m, k, name] : {F16Shape{513, 2560, "route"},
                                   F16Shape{96, 2560, "gates"},
                                   F16Shape{320, 10240, "hcdown"}}) {
    auto* w = Upload(Activations(m * k, 51U));
    auto* x = Upload(Activations(tokens * k, 52U));
    auto* y = static_cast<float*>(Zeros(tokens * m * sizeof(float)));
    const double ms = MedianMs(
        [&] {
          if (!gufo::hip::UnquantizedF16Gemm(w, x, y, tokens, m, k, nullptr,
                                             F16SplitPartials()))
            throw std::runtime_error("UnquantizedF16Gemm");
        },
        reps);
    report(name, ms, 2.0 * tokens * m * k,
           Hash(y, tokens * m * sizeof(float)));
    CheckHip(hipFree(w), "hipFree");
    CheckHip(hipFree(x), "hipFree");
    CheckHip(hipFree(y), "hipFree");
  }

  // HC up projection fused with the stream mixer: [tokens][320] gates over
  // four 2560-wide F16 streams into F16 and tiled Q8 mixer rows.
  {
    constexpr std::uint32_t hidden = 2560;
    constexpr std::uint32_t rank = 320;
    auto* w = Upload(Q8Weights(4 * hidden, rank, 51U));
    auto* low = Upload(Activations(std::size_t{tokens} * rank, 52U));
    auto* xn = Upload(Activations(std::size_t{tokens} * 4 * hidden, 53U));
    auto* mixed = static_cast<__half*>(
        Zeros(std::size_t{tokens} * hidden * sizeof(__half)));
    const std::size_t q8_bytes =
        ((tokens + 15) / 16) * std::size_t{hidden / 32} * 576;
    auto* mixed_q8 = Zeros(q8_bytes);
    const double ms = MedianMs(
        [&] {
          if (!q::HcMixF16Gemm(w, low, xn, nullptr, nullptr, mixed, mixed_q8,
                               nullptr, tokens, hidden, rank, nullptr))
            throw std::runtime_error("HcMixF16Gemm");
        },
        reps);
    report("hcmix", ms, 2.0 * tokens * 4 * hidden * rank,
           Hash(mixed, std::size_t{tokens} * hidden * sizeof(__half)) ^
               Hash(mixed_q8, q8_bytes));
    for (void* p :
         {static_cast<void*>(w), static_cast<void*>(low),
          static_cast<void*>(xn), static_cast<void*>(mixed), mixed_q8})
      CheckHip(hipFree(p), "hipFree");
  }

  // SSM projection fused with the four-tap convolution.
  {
    constexpr std::uint32_t m = 16384;
    constexpr std::uint32_t k = 2560;
    constexpr std::uint32_t channels = 10240;
    auto* w = Upload(Q8Weights(m, k, 21U));
    auto* x = Upload(Activations(std::size_t{tokens} * k, 22U));
    std::vector<float> conv(channels * 4);
    std::uint32_t seed = 23U;
    for (auto& v : conv)
      v = static_cast<float>(Next(&seed) % 1000) / 2000.0F;
    auto* conv_w = Upload(conv);
    auto* history =
        static_cast<float*>(Zeros(std::size_t{3} * channels * sizeof(float)));
    auto* qkvz =
        static_cast<float*>(Zeros(std::size_t{tokens} * m * sizeof(float)));
    auto* convolved = static_cast<float*>(
        Zeros(std::size_t{tokens} * channels * sizeof(float)));
    const double ms = MedianMs(
        [&] {
          if (!q::DenseF16SsmGemm(w, x, conv_w, history, qkvz, convolved,
                                  tokens, m, k, channels, 4, nullptr))
            throw std::runtime_error("DenseF16SsmGemm");
        },
        reps);
    report("ssm", ms, 2.0 * tokens * m * k,
           Hash(convolved, std::size_t{tokens} * channels * sizeof(float)));
    for (void* p : {static_cast<void*>(w), static_cast<void*>(x),
                    static_cast<void*>(conv_w), static_cast<void*>(history),
                    static_cast<void*>(qkvz), static_cast<void*>(convolved)})
      CheckHip(hipFree(p), "hipFree");
  }

  // Stacked attention projection: 24 query, 24 gate, 2 key and 2 value heads.
  {
    constexpr std::uint32_t heads = 24;
    constexpr std::uint32_t kv_heads = 2;
    constexpr std::uint32_t m = 2 * (heads + kv_heads) * 256;
    constexpr std::uint32_t k = 2560;
    auto* w = Upload(Q8Weights(m, k, 31U));
    auto* x = Upload(Activations(std::size_t{tokens} * k, 32U));
    std::vector<float> gamma(256, 1.0F);
    auto* q_gamma = Upload(gamma);
    auto* k_gamma = Upload(gamma);
    auto* position = Upload(std::vector<std::uint32_t>{0U});
    const std::size_t q_bytes =
        std::size_t{tokens} * heads * 256 * sizeof(float);
    const std::size_t kv_bytes =
        std::size_t{tokens} * kv_heads * 256 * sizeof(__half);
    auto* query = static_cast<float*>(Zeros(q_bytes));
    auto* gate = static_cast<float*>(Zeros(q_bytes));
    auto* keys = static_cast<__half*>(Zeros(kv_bytes));
    auto* values = static_cast<__half*>(Zeros(kv_bytes));
    const double ms = MedianMs(
        [&] {
          if (!q::AttentionF16Gemm(w, x, q_gamma, k_gamma, query, gate, keys,
                                   values, tokens, position, 1.0e7F, 1.0e-6F,
                                   nullptr, nullptr, {}, nullptr, 24, 2, 2560))
            throw std::runtime_error("AttentionF16Gemm");
        },
        reps);
    const std::uint64_t hash = Hash(query, q_bytes) ^ Hash(gate, q_bytes) ^
                               Hash(keys, kv_bytes) ^ Hash(values, kv_bytes);
    report("attn", ms, 2.0 * tokens * m * k, hash);
    for (void* p : {static_cast<void*>(w), static_cast<void*>(x),
                    static_cast<void*>(q_gamma), static_cast<void*>(k_gamma),
                    static_cast<void*>(position), static_cast<void*>(query),
                    static_cast<void*>(gate), static_cast<void*>(keys),
                    static_cast<void*>(values)})
      CheckHip(hipFree(p), "hipFree");
  }

  // BF16 indexer projections (query 512 x 2560, key 128 x 2560, and a TP2
  // rank's halves). Time the prepared library and native WMMA projections
  // at the requested width, then compare their outputs to CPU F32 dots.
  {
    constexpr int k = 2560;
    gufo::hip::HipblasLtGemm blas({.ignore_environment = true});
    const auto bf16 = [](std::size_t count, std::uint32_t seed, float scale) {
      std::vector<std::uint16_t> v(count);
      for (auto& e : v) {
        const float f =
            scale *
            static_cast<float>(static_cast<int>(Next(&seed) % 2001) - 1000) /
            1000.0F;
        std::uint32_t bits = 0;
        std::memcpy(&bits, &f, 4);
        e = static_cast<std::uint16_t>((bits + 0x7FFFU + ((bits >> 16) & 1U)) >>
                                       16);
      }
      return v;
    };
    const auto host = [](const float* d, std::size_t count) {
      std::vector<float> h(count);
      CheckHip(hipMemcpy(h.data(), d, count * 4, hipMemcpyDeviceToHost),
               "hipMemcpy");
      return h;
    };
    for (const int m : {512, 128, 256, 64}) {
      const auto weights = bf16(std::size_t{512} * k, 51U + m, 0.05F);
      const auto inputs = bf16(std::size_t{tokens} * k, 52U, 3.0F);
      auto* w = Upload(weights);
      auto* x = Upload(inputs);
      const std::size_t bytes = std::size_t{tokens} * m * sizeof(float);
      auto* y_lib = static_cast<float*>(Zeros(bytes));
      auto* y_own = static_cast<float*>(Zeros(bytes));
      auto* plan = blas.PrepareExact(HIP_R_16BF, tokens, m, k);
      if (!plan)
        throw std::runtime_error("missing BF16 workspace-free benchmark plan");
      const auto lib = [&] { blas.RunExact(*plan, w, x, y_lib, nullptr); };
      const auto own = [&](int n) {
        if (!q::DenseBf16Gemm(w, x, y_own, n, m, k, nullptr))
          throw std::runtime_error("native BF16 projection failed");
      };
      const int t = static_cast<int>(tokens);
      char name[16];
      std::snprintf(name, sizeof(name), "bf%d", m);
      std::printf("%s-lib", name);
      report("", MedianMs(lib, reps), 2.0 * tokens * m * k, Hash(y_lib, bytes));
      std::printf("%s-own", name);
      report("", MedianMs([&] { own(t); }, reps), 2.0 * tokens * m * k,
             Hash(y_own, bytes));
      lib();
      own(t);
      CheckHip(hipDeviceSynchronize(), "hipDeviceSynchronize");
      const std::size_t count = std::size_t{static_cast<unsigned>(t)} * m;
      const auto library = host(y_lib, count);
      const auto whole = host(y_own, count);
      const auto compare = [&](std::span<const float> a,
                               std::span<const float> b, std::size_t off) {
        const auto value = [](std::uint16_t v) {
          return std::bit_cast<float>(std::uint32_t{v} << 16);
        };
        return gufo::test::CheckDenseProjection(
            a, b, m, k,
            [&](std::size_t r, std::size_t j) {
              return value(weights[r * k + j]);
            },
            [&](std::size_t row, std::size_t j) {
              return value(inputs[(off + row) * k + j]);
            },
            name);
      };
      double worst = compare(library, whole, 0);
      for (const int offset : {1, 31, 37, 128, 777}) {
        if (offset >= t)
          continue;
        const int n = t - offset;
        if (!q::DenseBf16Gemm(w, x + std::size_t(offset) * k, y_own, n, m, k,
                              nullptr))
          throw std::runtime_error("native BF16 offset projection failed");
        CheckHip(hipDeviceSynchronize(), "hipDeviceSynchronize");
        const auto part =
            host(y_own, std::size_t{static_cast<unsigned>(n)} * m);
        worst = std::max(
            worst,
            compare(part, std::span(whole).subspan(std::size_t(offset) * m),
                    offset));
      }
      std::printf(
          "%s n %d: largest F32 dot error / sum of absolute products %.6g\n",
          name, t, worst);
      for (void* p : {static_cast<void*>(w), static_cast<void*>(x),
                      static_cast<void*>(y_lib), static_cast<void*>(y_own)})
        CheckHip(hipFree(p), "hipFree");
    }
  }
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "dense_gemm_bench: %s\n", e.what());
  return 1;
}
