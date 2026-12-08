// X2a reference GPU path for EXL3 projections; see reference.hpp. The trellis
// decode follows the X0 CPU reference (format.cpp), which mirrors upstream
// exllamav3 v1.6.5 (cdc785db, MIT, Copyright (c) 2025 Turboderp):
// exllamav3_ext/quant/exl3_dq.cuh and codebook.cuh. The codebook arithmetic
// is done in FP32 where it is exact and rounded once to FP16, which equals
// the upstream FP16 instructions bit for bit.

#include <algorithm>
#include <stdexcept>

#include "src/core/hip/hip_utils.hpp"
#include "src/core/quant/exl3/reference.hpp"
#include "src/core/quant/exl3/trellis.hpp"
#include "src/kernels/rocm/gemm/row_dot.hpp"

namespace gufo::quant::exl3 {
namespace {

namespace trellis = gufo::hip::exl3;

// One wave unpacks one 16x16 checkpoint tile in column-major output order.
template<int Code, class T>
__global__ void DequantKernel(hip::Exl3GemmProblem problem,
                              const hip::Exl3GemmProblem* device,
                              unsigned start, unsigned count, unsigned k,
                              T* out) {
  if (device) {
    problem = *device;
    if (!problem.rows)
      return;
  }
  const auto tile_index =
      std::size_t{blockIdx.x} * (blockDim.x / 32) + threadIdx.x / 32;
  const auto tk = tile_index / count, tn = tile_index % count;
  if (tk >= k / 16)
    return;
  const auto lane = threadIdx.x % 32;
  const auto tile =
      (std::size_t(tk) *
           (problem.trellis_rows ? problem.trellis_rows / 16 : count) +
       start + tn) *
      trellis::TileDwords(Code);
  trellis::Half2 pairs[4];
  trellis::DecodeLane<Code>(
      reinterpret_cast<const std::uint32_t*>(problem.trellis) + tile,
      trellis::MakeLaneWindow<Code>(lane), pairs);
#pragma unroll
  for (unsigned p = 0; p < 4; ++p) {
    const unsigned col = tn * 16 + lane / 4 + (p / 2) * 8;
    const unsigned row = tk * 16 + (lane % 4) * 2 + (p % 2) * 8;
    using Pair = T __attribute__((ext_vector_type(2)));
    const auto value = __builtin_convertvector(pairs[p], Pair);
    __builtin_memcpy(out + std::size_t(col) * k + row, &value, sizeof(value));
  }
}

template<class T>
void Dequant(std::uint8_t code, hip::Exl3GemmProblem problem,
             const hip::Exl3GemmProblem* device, unsigned start, unsigned n,
             unsigned k, T* out, hipStream_t stream) {
  static constexpr auto launch = trellis::TrellisLaunchTable(
      []<int Code>() { return &DequantKernel<Code, T>; });
  constexpr unsigned waves = 8;
  const auto tiles = std::size_t(k / 16) * (n / 16);
  if (!tiles)
    return;
  launch[code]<<<1 + (tiles - 1) / waves, waves * 32, 0, stream>>>(
      problem, device, start / 16, n / 16, k, out);
  HIP_CHECK(hipGetLastError());
}

__global__ void RotateKernel(const float* x, std::size_t x_stride,
                             const _Float16* pre, const _Float16* post,
                             float* out, std::size_t out_stride) {
  const unsigned lane = threadIdx.x;
  const std::size_t col =
      std::size_t(blockIdx.x) * trellis::kSegment + lane * 4;
  float values[4];
#pragma unroll
  for (unsigned j = 0; j < 4; ++j) {
    values[j] = x[blockIdx.y * x_stride + col + j];
    if (pre)
      values[j] *= static_cast<float>(pre[col + j]);
  }
  if (post) {
    trellis::RestoreOutputValues(values, lane, post + col);
  } else {
    trellis::Butterfly128(values, lane);
#pragma unroll
    for (auto& value : values)
      value *= trellis::kHadamardScale;
  }
#pragma unroll
  for (unsigned j = 0; j < 4; ++j)
    out[blockIdx.y * out_stride + col + j] = values[j];
}

}  // namespace

void LaunchReferenceDequantF32(const DeviceLinear& linear, std::size_t n_begin,
                               std::size_t n_count, float* out,
                               hipStream_t stream) {
  if (n_begin % 16 != 0 || n_count % 16 != 0 || n_begin > linear.n ||
      n_count > linear.n - n_begin) {
    throw std::invalid_argument("EXL3 reference dequant: bad column range");
  }
  Dequant(linear.LaunchCode(),
          {linear.trellis, nullptr, nullptr, nullptr, 0, linear.n}, nullptr,
          n_begin, n_count, linear.k, out, stream);
}

void LaunchDequantF16(std::uint8_t code, hip::Exl3GemmProblem problem,
                      const hip::Exl3GemmProblem* device, unsigned n,
                      unsigned k, void* out, hipStream_t stream) {
  Dequant(code, problem, device, 0, n, k, static_cast<_Float16*>(out), stream);
}

void LaunchReferenceRotateRows(const float* x, std::size_t x_stride,
                               std::size_t rows, std::size_t width,
                               const std::uint16_t* pre,
                               const std::uint16_t* post, float* out,
                               std::size_t out_stride, hipStream_t stream) {
  if (width % 128 != 0)
    throw std::invalid_argument("EXL3 rotation width % 128");
  if (rows == 0 || width == 0)
    return;
  hipLaunchKernelGGL(
      RotateKernel,
      dim3(static_cast<unsigned>(width / 128), static_cast<unsigned>(rows)),
      dim3(32), 0, stream, x, x_stride, reinterpret_cast<const _Float16*>(pre),
      reinterpret_cast<const _Float16*>(post), out, out_stride);
  HIP_CHECK(hipGetLastError());
}

void LaunchReferenceProjection(const DeviceLinear& linear, const float* x,
                               std::size_t x_stride, std::size_t rows, float* y,
                               std::size_t y_stride,
                               const ReferenceScratch& scratch,
                               hipStream_t stream) {
  const std::size_t k = linear.k, n = linear.n;
  if (rows == 0)
    return;
  if (!k || !n || rows > scratch.rotated_elements / k) {
    throw std::runtime_error("EXL3 reference: rotated scratch too small");
  }
  const std::size_t chunk =
      std::min<std::size_t>(n, scratch.weight_elements / k / 128 * 128);
  if (chunk == 0)
    throw std::runtime_error("EXL3 reference: weight scratch too small");
  LaunchReferenceRotateRows(x, x_stride, rows, k, linear.suh, nullptr,
                            scratch.rotated, k, stream);
  for (std::size_t n0 = 0; n0 < n; n0 += chunk) {
    const std::size_t count = std::min(chunk, n - n0);
    LaunchReferenceDequantF32(linear, n0, count, scratch.weight, stream);
    gufo::hip::gemm::LaunchRows(
        scratch.weight, scratch.rotated, y + n0, static_cast<unsigned>(rows),
        static_cast<unsigned>(count), linear.k, linear.k, y_stride, stream);
    HIP_CHECK(hipGetLastError());
  }
  LaunchReferenceRotateRows(y, y_stride, rows, n, nullptr, linear.svh, y,
                            y_stride, stream);
}

}  // namespace gufo::quant::exl3
