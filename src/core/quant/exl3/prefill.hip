#include "src/core/quant/exl3/coverage.hpp"
#include "src/core/quant/exl3/reference.hpp"
#include "src/kernels/rocm/gemm/half_wmma.hpp"

namespace gufo::hip {
bool Exl3PrefillSupported(const quant::exl3::DeviceLinear& linear) noexcept {
  return Exl3GemmShapeSupported(linear.k, linear.n, linear.rate,
                                linear.codebook);
}

bool Exl3GemmShapeSupported(std::uint32_t k, std::uint32_t n,
                            quant::exl3::BitRate rate,
                            quant::exl3::Codebook codebook) noexcept {
  return quant::exl3::FastKernelsSupport(codebook, rate, k, n);
}

namespace {

struct DenseLaunch {
  Exl3GemmProblem direct;
  const Exl3GemmProblem* problems;
  unsigned rows, n, k, count;
  hipStream_t stream;

  template<int BM, int BN, int WM, int WN, int Code, HalfEpilogue Epilogue>
  void Run(const void* weights, unsigned group_count) const {
    constexpr auto type = Code ? core::GgmlType::kQ8_0 : core::GgmlType::kF16;
    HalfPrefillGemmKernel<BM, BN, WM, WN, type, Epilogue, !Code, type, Code, 1>
        <<<dim3(1 + (rows - 1) / BN, n / BM, group_count), WM * WN * 32, 0,
           stream>>>(weights, static_cast<const short*>(direct.x), direct.y,
                     rows, n, k, reinterpret_cast<const float*>(direct.svh),
                     problems);
    HIP_CHECK(hipGetLastError());
  }

  template<int Code, HalfEpilogue Epilogue>
  void Trellis() const {
    if (rows <= 64)
      Run<128, 64, 4, 2, Code, Epilogue>(direct.trellis, count);
    else
      Run<128, gemm::kDenseTrellisTokens, 4, 8, Code, Epilogue>(direct.trellis,
                                                                count);
  }

  template<HalfEpilogue Epilogue>
  void Launch(std::uint8_t code, std::span<std::uint16_t> weights) {
    if (gemm::StageTrellisWeights(rows)) {
      if (weights.size() < std::size_t{k} * n)
        throw std::invalid_argument("EXL3 prefill weight scratch too small");
      for (unsigned i = 0; i < count; ++i) {
        quant::exl3::LaunchDequantF16(code, direct, problems, n, k,
                                      weights.data(), stream);
        Run<128, 64, 4, 2, 0, Epilogue>(weights.data(), 1);
        if (problems)
          ++problems;
      }
    } else {
      static constexpr auto launch = exl3::TrellisLaunchTable(
          []<int Code>() { return &DenseLaunch::Trellis<Code, Epilogue>; });
      (this->*launch[code])();
    }
  }

  void Launch(std::uint8_t code, bool residual,
              std::span<std::uint16_t> weights) {
    if (residual)
      Launch<HalfEpilogue::kResidual>(code, weights);
    else
      Launch<HalfEpilogue::kStore>(code, weights);
  }
};

}  // namespace

void LaunchExl3PrefillGemm(const quant::exl3::DeviceLinear& linear,
                           const void* x, float* y, std::size_t batch,
                           bool residual, hipStream_t stream,
                           std::span<std::uint16_t> weights) {
  if (!Exl3PrefillSupported(linear) || batch == 0) {
    throw std::invalid_argument("EXL3 prefill GEMM: unsupported projection");
  }
  DenseLaunch{{linear.trellis, linear.svh, x, y, 0, linear.n},
              nullptr,
              static_cast<unsigned>(batch),
              linear.n,
              linear.k,
              1,
              stream}
      .Launch(linear.LaunchCode(), residual, weights);
}

void LaunchExl3PrefillGemmGrouped(
    const Exl3GemmProblem* problems, std::size_t count, std::size_t max_rows,
    std::uint32_t k, std::uint32_t n, quant::exl3::BitRate rate,
    quant::exl3::Codebook codebook, bool residual, hipStream_t stream,
    std::span<std::uint16_t> weights, exl3::BoundTrellisCode format) {
  if (!Exl3GemmShapeSupported(k, n, rate, codebook) || count == 0 ||
      count > 65535) {
    throw std::invalid_argument("EXL3 grouped GEMM: unsupported problem set");
  }
  if (max_rows == 0)
    return;
  DenseLaunch{{},    problems, static_cast<unsigned>(max_rows),
              n,     k,        static_cast<unsigned>(count),
              stream}
      .Launch(format.Get(codebook, rate), residual, weights);
}

namespace {

template<int Bits, int Mode = 2>
void LaunchBucketTiles(const quant::exl3::DeviceLinear* device_bank,
                       const Exl3PrefillBucket* device_buckets,
                       const std::uint32_t* device_bucket_count,
                       std::uint32_t max_buckets, std::uint32_t tile_rows,
                       const std::uint16_t* input, float* inner,
                       std::uint32_t k, std::uint32_t n, hipStream_t stream,
                       const std::int32_t* row_exponents = nullptr) {
  using gufo::core::GgmlType;
  // 128 weight rows per block; the token tile is the smallest of 16/32/64
  // covering tile_rows (64 also takes 65-128-row buckets on a 128 tile). Every
  // tile accumulates each output over k in the same order, so values do not
  // depend on the tile chosen.
  const auto args = [&](auto kernel, unsigned threads) {
    kernel<<<dim3(1, n / 128, max_buckets), threads, 0, stream>>>(
        device_bank, reinterpret_cast<const short*>(input), inner, 0,
        static_cast<int>(n), static_cast<int>(k),
        reinterpret_cast<const float*>(device_bucket_count), device_buckets,
        row_exponents, 3, 0, 0);
  };
  constexpr auto kStore = HalfEpilogue::kStore;
  if (tile_rows <= 16)
    args(HalfPrefillGemmKernel<128, 16, 8, 1, GgmlType::kQ8_0, kStore, false,
                               GgmlType::kQ8_0, Bits, Mode>,
         256);
  else if (tile_rows <= 32)
    args(HalfPrefillGemmKernel<128, 32, 4, 2, GgmlType::kQ8_0, kStore, false,
                               GgmlType::kQ8_0, Bits, Mode>,
         256);
  else {
    // Eight waves (8 x 1), each one 16-row strip over the 64 tokens and four
    // decoded tiles per stage: 7-12 % less time than 2 x 2 at Flash-Next's
    // 2560 -> 640 and 640 -> 2560 expert shapes, uniform and skewed routing
    // (97-106 VGPRs, no scratch;
    // tools/qwen4exp/bench/experiments/prefill_tile_variants_bench.hip),
    // bit-identical (the same K order per output).
    args(HalfPrefillGemmKernel<128, 64, 8, 1, GgmlType::kQ8_0, kStore, false,
                               GgmlType::kQ8_0, Bits, Mode>,
         256);
    // Hot experts' 65-128-row buckets: one weight decode per 128 tokens
    // (150 VGPRs, no scratch); each kernel takes only its own bucket class.
    args(HalfPrefillGemmKernel<128, 128, 8, 1, GgmlType::kQ8_0, kStore, false,
                               GgmlType::kQ8_0, Bits, Mode>,
         256);
  }
}

}  // namespace

Exl3BucketLaunch ResolveExl3BucketLaunch(quant::exl3::BitRate rate,
                                         quant::exl3::Codebook codebook,
                                         bool half) {
  Exl3BucketLaunch launch = nullptr;
  exl3::DispatchTrellisCode(codebook, rate, [&]<int Code>() {
    launch = half ? LaunchBucketTiles<Code, 3> : LaunchBucketTiles<Code, 2>;
  });
  return launch;
}

void LaunchExl3PrefillBucketInnerHalf(
    const quant::exl3::DeviceLinear* device_bank,
    const Exl3PrefillBucket* device_buckets,
    const std::uint32_t* device_bucket_count, std::uint32_t max_buckets,
    std::uint32_t tile_rows, const std::uint16_t* input, std::uint16_t* inner,
    std::uint32_t k, std::uint32_t n, quant::exl3::BitRate rate,
    quant::exl3::Codebook codebook, const std::int32_t* row_exponents,
    hipStream_t stream) {
  if (!Exl3GemmShapeSupported(k, n, rate, codebook) || tile_rows == 0 ||
      tile_rows > 64 || max_buckets > 65535 || device_bank == nullptr ||
      device_buckets == nullptr || device_bucket_count == nullptr ||
      input == nullptr || inner == nullptr) {
    throw std::invalid_argument("EXL3 FP16 bucket GEMM: unsupported call");
  }
  if (max_buckets == 0)
    return;
  auto* out = reinterpret_cast<float*>(inner);
  ResolveExl3BucketLaunch(rate, codebook, true)(
      device_bank, device_buckets, device_bucket_count, max_buckets, tile_rows,
      input, out, k, n, stream, row_exponents);
  HIP_CHECK(hipGetLastError());
}

void LaunchExl3PrefillBucketInner(
    const quant::exl3::DeviceLinear* device_bank,
    const Exl3PrefillBucket* device_buckets,
    const std::uint32_t* device_bucket_count, std::uint32_t max_buckets,
    std::uint32_t tile_rows, const std::uint16_t* input, float* inner,
    std::uint32_t k, std::uint32_t n, quant::exl3::BitRate rate,
    quant::exl3::Codebook codebook, hipStream_t stream) {
  if (!Exl3GemmShapeSupported(k, n, rate, codebook) || tile_rows == 0 ||
      tile_rows > 64 || max_buckets > 65535 || device_bank == nullptr ||
      device_buckets == nullptr || device_bucket_count == nullptr ||
      input == nullptr || inner == nullptr) {
    throw std::invalid_argument("EXL3 bucket GEMM: unsupported call");
  }
  if (max_buckets == 0)
    return;
  ResolveExl3BucketLaunch(rate, codebook, false)(
      device_bank, device_buckets, device_bucket_count, max_buckets, tile_rows,
      input, inner, k, n, stream, nullptr);
  HIP_CHECK(hipGetLastError());
}

}  // namespace gufo::hip
