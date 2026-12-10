#include "src/core/quant/exl3/coverage.hpp"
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

using gemm::PrefillTile;

template<int Bits, HalfEpilogue Epilogue, int Grouped>
void LaunchExl3Tile(PrefillTile tile, const void* w, const void* x, float* y,
                    std::size_t rows, std::uint32_t n, std::uint32_t k,
                    const void* svh, const void* problems, unsigned count,
                    hipStream_t stream) {
  using gufo::core::GgmlType;
  const auto args = [&](auto kernel, unsigned tokens, unsigned channels,
                        unsigned threads) {
    kernel<<<dim3(static_cast<unsigned>((rows + tokens - 1) / tokens),
                  n / channels, count),
             threads, 0, stream>>>(
        w, static_cast<const short*>(x), y, static_cast<int>(rows),
        static_cast<int>(n), static_cast<int>(k),
        static_cast<const float*>(svh), problems, nullptr,
        tile == PrefillTile::kWeightReuse ? 0u : 3u, 0, 0, 0);
  };
  switch (tile) {
    case PrefillTile::kNarrow:
      args(HalfPrefillGemmKernel<128, 64, 4, 2, GgmlType::kQ8_0, Epilogue,
                                 false, GgmlType::kQ8_0, Bits, Grouped>,
           64, 128, 256);
      break;
    case PrefillTile::kWeightReuse:
    case PrefillTile::kWide:
      args(HalfPrefillGemmKernel<256, 256, 8, 4, GgmlType::kQ8_0, Epilogue,
                                 false, GgmlType::kQ8_0, Bits, Grouped>,
           256, 256, 1024);
      break;
    case PrefillTile::kCompact:
      if constexpr (exl3::CodeRate(Bits) == 5 && Grouped == 1 &&
                    Epilogue == HalfEpilogue::kStore) {
        args(HalfPrefillGemmKernel<128, 128, 4, 2, GgmlType::kQ8_0, Epilogue,
                                   false, GgmlType::kQ8_0, Bits, Grouped, 2>,
             128, 128, 256);
        break;
      }
      [[fallthrough]];
    case PrefillTile::kWideHalf:
      args(HalfPrefillGemmKernel<128, 256, 4, 8, GgmlType::kQ8_0, Epilogue,
                                 false, GgmlType::kQ8_0, Bits, Grouped>,
           256, 128, 1024);
      break;
  }
}

template<int Grouped>
void LaunchExl3Format(std::uint8_t code, bool residual, PrefillTile tile,
                      const void* w, const void* x, float* y, std::size_t rows,
                      std::uint32_t n, std::uint32_t k, const void* svh,
                      const void* problems, unsigned count,
                      hipStream_t stream) {
  static constexpr auto store = exl3::TrellisLaunchTable([]<int Code>() {
    return &LaunchExl3Tile<Code, HalfEpilogue::kStore, Grouped>;
  });
  static constexpr auto add = exl3::TrellisLaunchTable([]<int Code>() {
    return &LaunchExl3Tile<Code, HalfEpilogue::kResidual, Grouped>;
  });
  (residual ? add : store)[code](tile, w, x, y, rows, n, k, svh, problems,
                                 count, stream);
}

}  // namespace

void LaunchExl3PrefillGemm(const quant::exl3::DeviceLinear& linear,
                           const void* x, float* y, std::size_t batch,
                           bool residual, hipStream_t stream) {
  if (!Exl3PrefillSupported(linear) || batch == 0) {
    throw std::invalid_argument("EXL3 prefill GEMM: unsupported projection");
  }
  LaunchExl3Format<0>(
      linear.LaunchCode(), residual,
      gemm::SelectPrefillTile(batch, linear.n, linear.k, 0, false, false),
      linear.trellis, x, y, batch, linear.n, linear.k, linear.svh, nullptr, 1,
      stream);
  HIP_CHECK(hipGetLastError());
}

void LaunchExl3PrefillGemmGrouped(const Exl3GemmProblem* problems,
                                  std::size_t count, std::size_t max_rows,
                                  std::uint32_t k, std::uint32_t n,
                                  quant::exl3::BitRate rate,
                                  quant::exl3::Codebook codebook, bool residual,
                                  hipStream_t stream, bool strided_trellis,
                                  unsigned compute_units,
                                  exl3::BoundTrellisCode format) {
  if (!Exl3GemmShapeSupported(k, n, rate, codebook) || count == 0 ||
      count > 65535) {
    throw std::invalid_argument("EXL3 grouped GEMM: unsupported problem set");
  }
  if (max_rows == 0)
    return;
  const bool single_store = !strided_trellis && !residual && count == 1;
  if (single_store && !compute_units) {
    int device, units;
    HIP_CHECK(hipGetDevice(&device));
    HIP_CHECK(hipDeviceGetAttribute(
        &units, hipDeviceAttributeMultiprocessorCount, device));
    compute_units = units;
  }
  const auto tile =
      gemm::SelectPrefillTile(max_rows, n, k, compute_units, single_store,
                              rate == quant::exl3::BitRate{5});
  const auto code = format.Get(codebook, rate);
  if (strided_trellis)
    LaunchExl3Format<4>(code, residual, tile, nullptr, nullptr, nullptr,
                        max_rows, n, k, nullptr, problems,
                        static_cast<unsigned>(count), stream);
  else
    LaunchExl3Format<1>(code, residual, tile, nullptr, nullptr, nullptr,
                        max_rows, n, k, nullptr, problems,
                        static_cast<unsigned>(count), stream);
  HIP_CHECK(hipGetLastError());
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
        row_exponents, 3, 0, 0, 0);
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
