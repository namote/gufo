#ifndef GUFO_CORE_QUANT_EXL3_PREFILL_GEMM_HPP_
#define GUFO_CORE_QUANT_EXL3_PREFILL_GEMM_HPP_

#include <cstddef>
#include <cstdint>
#include <span>

#include "src/core/quant/exl3/device.hpp"
#include "src/core/quant/exl3/prefill_bucket.hpp"
#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>
namespace gufo::hip {
struct Exl3RotateProblem;
// EXL3 trellis-decode WMMA GEMM (model-independent API). x is the FP16
// rotated input [rows][k] (H(suh * x) per 128 elements, row-major,
// LaunchExl3RotateRows); y [rows][n] FP32 receives svh * H(x W') (residual:
// added to y). The FP16 WMMA accumulation bound is (k / 16) * 2^-23 relative L2
// (X3-RESULTS.md). Supported: every format of the checkpoint loader (K1..K8
// of mul1, mcg and 3inst; K1.5..K3.5 of mul1), n and k positive multiples of
// 128.
[[nodiscard]] bool Exl3GemmShapeSupported(
    std::uint32_t k, std::uint32_t n, quant::exl3::BitRate rate,
    quant::exl3::Codebook codebook) noexcept;
[[nodiscard]] bool Exl3PrefillSupported(
    const quant::exl3::DeviceLinear& linear) noexcept;
void LaunchExl3PrefillGemm(const quant::exl3::DeviceLinear& linear,
                           const void* x, float* y, std::size_t batch,
                           bool residual, hipStream_t stream);
// One problem of a grouped launch (an expert bucket). Device memory.
struct Exl3GemmProblem {
  const std::uint16_t* trellis;  // [k/16][n/16][16K]
  const std::uint16_t* svh;      // FP16 [n]
  const void* x;                 // FP16 rotated rows [rows][k]
  float* y;                      // [rows][n] FP32
  std::uint32_t rows;            // 0 skips the problem
  // Parent output width for an aligned slice; zero means n.
  std::uint32_t trellis_rows;
};
/// Host launch values, copied into kernel arguments before returning. The
/// device descriptor tables may be reused on the same stream after GEMM;
/// no mapped host descriptor is overwritten while the GPU still reads it.
struct Exl3DensePrefillProblem {
  const std::uint16_t* trellis;
  const std::uint16_t* suh;
  const std::uint16_t* svh;
  const float* x;
  std::size_t x_stride;
  std::uint16_t* rotated;
  float* y;
  std::uint32_t rows;
  std::uint32_t trellis_rows{0};
};
void PrepareExl3DensePrefill(std::span<const Exl3DensePrefillProblem> problems,
                             Exl3RotateProblem* rotations,
                             Exl3GemmProblem* gemms, hipStream_t stream);

// Every problem of `problems` (device array, count <= 65535) with the same k,
// n, rate and codebook, in one launch; blocks past a problem's rows exit.
// max_rows bounds every problem's rows and picks the tile (<= 64: narrow). When
// strided_trellis is true, trellis_rows supplies the parent K-step stride;
// trellis/svh already point at a 128-channel-aligned output slice of width n.
void LaunchExl3PrefillGemmGrouped(
    const Exl3GemmProblem* problems, std::size_t count, std::size_t max_rows,
    std::uint32_t k, std::uint32_t n, quant::exl3::BitRate rate,
    quant::exl3::Codebook codebook, bool residual, hipStream_t stream,
    bool strided_trellis = false, unsigned compute_units = 0,
    exl3::BoundTrellisCode format = {});
/// Pre-bound expert WMMA kernel for either FP32 or FP16 storage. In FP16
/// mode the storage at output is a packed array of half elements.
using Exl3BucketLaunch = void (*)(const quant::exl3::DeviceLinear*,
                                  const Exl3PrefillBucket*,
                                  const std::uint32_t*, std::uint32_t,
                                  std::uint32_t, const std::uint16_t*, float*,
                                  std::uint32_t, std::uint32_t, hipStream_t,
                                  const std::int32_t*);
Exl3BucketLaunch ResolveExl3BucketLaunch(quant::exl3::BitRate rate,
                                         quant::exl3::Codebook codebook,
                                         bool half);

// Raw inner products of expert buckets (Flash-Next routed prefill): for
// every active descriptor b < min(*device_bucket_count, max_buckets) and
// row r < count, inner[(first + r) * n + j] = sum_i input[(first + r) * k +
// i] * W'[i][j] in FP32 for the bank's expert (its trellis only; no output
// Hadamard, svh or suh). input is the FP16 rotated slab [rows][k], inner
// [rows][n], both packed; rows past count are neither read nor written. The
// count is read on the device (graph-replay safe). Each value depends only
// on its own input row and expert, never on the partition into buckets,
// tile_rows or its position in a tile. Bank entries must have `codebook` and
// `rate` (any Exl3GemmShapeSupported format) with this k and n (checked on
// the device: a mismatching
// bucket writes NaN); k and n multiples of 128, tile_rows 1..64 (16/32/64
// are the tuned tiles). Every count <= tile_rows, except that with
// tile_rows > 32 a bucket may also hold 65..128 rows (a hot expert's).
void LaunchExl3PrefillBucketInner(
    const quant::exl3::DeviceLinear* device_bank,
    const Exl3PrefillBucket* device_buckets,
    const std::uint32_t* device_bucket_count, std::uint32_t max_buckets,
    std::uint32_t tile_rows, const std::uint16_t* input, float* inner,
    std::uint32_t k, std::uint32_t n, quant::exl3::BitRate rate,
    quant::exl3::Codebook codebook, hipStream_t stream);
// y[r][j] = sum_i w[j][i] * x[r][i] for unquantized FP16 weights w
// [m][k] and FP16 rows x [rows][k]; FP32 accumulation in one WMMA chain per
// output in K order (independent of rows or tiling). k % 16 == 0.
void LaunchPlainF16PrefillGemm(const void* w, const void* x, float* y,
                               std::size_t rows, std::uint32_t m,
                               std::uint32_t k, hipStream_t stream);
// LaunchExl3PrefillBucketInner with FP16 outputs: each value (divided first
// by 2^row_exponents[row] when that entry is positive; row_exponents is
// indexed by the packed input row and may be null) rounded once to FP16.
void LaunchExl3PrefillBucketInnerHalf(
    const quant::exl3::DeviceLinear* device_bank,
    const Exl3PrefillBucket* device_buckets,
    const std::uint32_t* device_bucket_count, std::uint32_t max_buckets,
    std::uint32_t tile_rows, const std::uint16_t* input, std::uint16_t* inner,
    std::uint32_t k, std::uint32_t n, quant::exl3::BitRate rate,
    quant::exl3::Codebook codebook, const std::int32_t* row_exponents,
    hipStream_t stream);
}  // namespace gufo::hip
#endif  // defined(ENGINE_ENABLE_HIP)
#endif  // GUFO_CORE_QUANT_EXL3_PREFILL_GEMM_HPP_
