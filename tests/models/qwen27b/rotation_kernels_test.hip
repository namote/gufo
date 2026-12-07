// GPU checks of the 128-point input rotation (rotated GGUF, plan R2 ①).
//
// Rotated Q8 producer outputs are decoded against CPU normalization, gating and
// rotation. Float and narrowed outputs use the same signed F32 rotation oracle.

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/hip/detail/hadamard.hpp"
#include "src/kernels/rocm/gemm/prefill_fp16.hpp"
#include "src/kernels/rocm/gemm/projection_ops.hpp"
#include "src/kernels/rocm/rotation/ops.hpp"
#include "src/kernels/rocm/norm/projection_ops.hpp"
#include "tests/core/dense_reference.hpp"
#include "tests/core/quant/q8_reference.hpp"
#include "tests/core/quant/rotation_reference.hpp"

namespace {

using gufo::test::rotation::RotateRow;
namespace hadamard = gufo::hip::hadamard;

int failures = 0;

void Check(hipError_t status, std::string_view operation) {
  if (status != hipSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(status));
  }
}

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
  }
}

template<typename T>
class Device {
public:
  explicit Device(std::size_t count, int fill_byte = 0) : count_(count) {
    Check(hipMalloc(&data_, std::max<std::size_t>(count, 1) * sizeof(T)),
          "hipMalloc");
    Check(hipMemset(data_, fill_byte,
                    std::max<std::size_t>(count, 1) * sizeof(T)),
          "hipMemset");
  }
  explicit Device(const std::vector<T>& host) : Device(host.size()) {
    Check(hipMemcpy(data_, host.data(), host.size() * sizeof(T),
                    hipMemcpyHostToDevice),
          "upload");
  }
  ~Device() { (void)hipFree(data_); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  [[nodiscard]] T* get() const { return data_; }
  [[nodiscard]] std::vector<T> Read() const {
    Check(hipDeviceSynchronize(), "synchronize");
    std::vector<T> host(count_);
    Check(hipMemcpy(host.data(), data_, count_ * sizeof(T),
                    hipMemcpyDeviceToHost),
          "download");
    return host;
  }

private:
  T* data_{nullptr};
  std::size_t count_{0};
};

std::vector<float> Random(std::size_t n, std::uint32_t seed, float scale) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> normal(0.0F, scale);
  std::vector<float> values(n);
  for (auto& value : values) {
    value = normal(rng);
  }
  // Activation outliers, the case the rotation exists for.
  for (std::size_t i = 7; i < n; i += 997) {
    values[i] *= 40.0F;
  }
  return values;
}

std::vector<std::uint32_t> RandomSigns(std::size_t k, std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<std::uint32_t> bits(k / 32);
  for (auto& word : bits) {
    word = rng();
  }
  return bits;
}

std::vector<float> RotateRowsCpu(std::vector<float> rows, std::size_t k,
                                 const std::vector<std::uint32_t>& bits) {
  for (std::size_t r = 0; r * k < rows.size(); ++r) {
    RotateRow(std::span<float>(rows.data() + r * k, k), bits);
  }
  return rows;
}

// F32 butterfly accumulation is bounded by the absolute inputs of each
// segment, including near cancellation. Add the rounding unit of the output
// format when the producer narrows its result.
template<class Decode>
void CheckRotation(const std::vector<float>& input, std::size_t width,
                   const std::vector<std::uint32_t>& signs, Decode actual,
                   float unit, float underflow, const std::string& label) {
  const auto expected = RotateRowsCpu(input, width, signs);
  for (std::size_t base = 0; base < input.size(); base += hadamard::kSegment) {
    float magnitude = 0;
    for (float v : std::span(input).subspan(base, hadamard::kSegment))
      magnitude += std::abs(v) * hadamard::kHadamard128Scale;
    for (std::size_t j = base; j < base + hadamard::kSegment; ++j) {
      const float error = std::abs(actual(j) - expected[j]);
      const float limit =
          0x1p-17F * magnitude + unit * std::abs(expected[j]) + underflow;
      if (!(error <= limit)) {
        Expect(false, label + " differs from CPU at " + std::to_string(j));
        return;
      }
    }
  }
}

void CheckFloatRotation(const std::vector<float>& got,
                        const std::vector<float>& input, std::size_t k,
                        const std::vector<std::uint32_t>& signs,
                        const std::string& label) {
  CheckRotation(
      input, k, signs, [&](std::size_t i) { return got[i]; }, 0, 0, label);
}

// --- Device helper layouts ------------------------------------------------

template<unsigned E>
__global__ void LanesKernel(float* data, const std::uint32_t* signs) {
  constexpr unsigned kLanes = hadamard::kSegment / E;
  const unsigned lane = threadIdx.x % kLanes;
  float* segment = data + (threadIdx.x / kLanes) * hadamard::kSegment;
  float v[E];
  for (unsigned j = 0; j < E; ++j) {
    v[j] = segment[lane * E + j];
  }
  hadamard::RotateSegmentLanes<E>(
      v, signs + (threadIdx.x / kLanes) * hadamard::kSignWordsPerSegment, lane);
  for (unsigned j = 0; j < E; ++j) {
    segment[lane * E + j] = v[j];
  }
}

template<unsigned E>
__global__ void StridedKernel(float* data, const std::uint32_t* signs) {
  constexpr unsigned kLanes = hadamard::kSegment / E;
  const unsigned lane = threadIdx.x % kLanes;
  float* segment = data + (threadIdx.x / kLanes) * hadamard::kSegment;
  float v[E];
  for (unsigned j = 0; j < E; ++j) {
    v[j] = segment[lane + kLanes * j];
  }
  hadamard::RotateSegmentStrided<E>(
      v, signs + (threadIdx.x / kLanes) * hadamard::kSignWordsPerSegment, lane);
  for (unsigned j = 0; j < E; ++j) {
    segment[lane + kLanes * j] = v[j];
  }
}

__global__ void LdsRowKernel(float* data, const std::uint32_t* signs,
                             std::size_t dim) {
  extern __shared__ float row[];
  for (std::size_t i = threadIdx.x; i < dim; i += blockDim.x) {
    row[i] = data[i];
  }
  __syncthreads();
  hadamard::RotateRowSegments<32>(row, dim, signs, threadIdx.x, blockDim.x);
  __syncthreads();
  for (std::size_t i = threadIdx.x; i < dim; i += blockDim.x) {
    data[i] = row[i];
  }
}

void TestHelpers() {
  // Two segments (256 values) per layout; wave32 holds 32 lanes.
  constexpr std::size_t k = 256;
  const auto input = Random(k, 1, 1.0F);
  const auto bits = RandomSigns(k, 2);
  Device<std::uint32_t> signs(bits);
  {
    Device<float> data(input);
    LanesKernel<4><<<1, 64>>>(data.get(), signs.get());
    CheckFloatRotation(data.Read(), input, k, bits, "RotateSegmentLanes<4>");
  }
  {
    Device<float> data(input);
    LanesKernel<8><<<1, 32>>>(data.get(), signs.get());
    CheckFloatRotation(data.Read(), input, k, bits, "RotateSegmentLanes<8>");
  }
  {
    Device<float> data(input);
    StridedKernel<4><<<1, 64>>>(data.get(), signs.get());
    CheckFloatRotation(data.Read(), input, k, bits, "RotateSegmentStrided<4>");
  }
  {
    Device<float> data(input);
    StridedKernel<8><<<1, 32>>>(data.get(), signs.get());
    CheckFloatRotation(data.Read(), input, k, bits, "RotateSegmentStrided<8>");
  }
  // The LDS row helper serves norm rows (5120, 6144); a 17408-float row
  // would exceed the 64 KiB of LDS a workgroup can allocate.
  for (const std::size_t dim : {5120U, 6144U}) {
    const auto row = Random(dim, 3, 1.0F);
    const auto row_bits = RandomSigns(dim, 4);
    Device<float> data(row);
    Device<std::uint32_t> row_signs(row_bits);
    LdsRowKernel<<<1, 256, dim * sizeof(float)>>>(data.get(), row_signs.get(),
                                                  dim);
    Check(hipGetLastError(), "LdsRowKernel launch");
    CheckFloatRotation(data.Read(), row, dim, row_bits,
                       "RotateRowSegments dim " + std::to_string(dim));
  }
}

// --- Standalone FP32 rotation (decode / verification) ---------------------

void TestStandalone() {
  for (const std::size_t k : {5120U, 6144U, 17408U}) {
    for (const std::size_t rows : {1U, 3U, 8U}) {
      const auto input = Random(rows * k, 10 + k + rows, 1.0F);
      const auto bits = RandomSigns(k, 20 + k);
      Device<float> data(input);
      Device<std::uint32_t> signs(bits);
      gufo::hip::LaunchRotateRowsFp32(data.get(), signs.get(), rows, k);
      CheckFloatRotation(data.Read(), input, k, bits,
                         "LaunchRotateRowsFp32 k " + std::to_string(k) +
                             " rows " + std::to_string(rows));
    }
  }
}

// --- Norm producers --------------------------------------------------------

void NormalizeRowsCpu(std::vector<float>& values,
                      std::span<const float> weights) {
  for (std::size_t start = 0; start < values.size(); start += weights.size()) {
    float* row = values.data() + start;
    const float inv =
        gufo::test::ProjectionInvRms(std::span(row, weights.size()), 1e-6F);
    for (std::size_t j = 0; j < weights.size(); ++j)
      row[j] = row[j] * inv * weights[j];
  }
}

void TestDecodeNorm() {
  for (const std::size_t dim : {5120U, 6144U}) {
    const auto x = Random(dim, 30, 2.0F);
    const auto w = Random(dim, 31, 1.0F);
    const auto bits = RandomSigns(dim, 32);
    Device<float> dx(x), dw(w), plain(dim), rotated(dim);
    Device<std::uint32_t> signs(bits);
    gufo::hip::LaunchRMSNorm(dx.get(), dw.get(), plain.get(), dim, 1e-6F);
    gufo::hip::LaunchRMSNormRotated(dx.get(), dw.get(), rotated.get(), dim,
                                    1e-6F, signs.get());
    auto normalized = x;
    NormalizeRowsCpu(normalized, w);
    const auto unrotated = plain.Read();
    for (std::size_t i = 0; i < dim; ++i)
      Expect(std::abs(unrotated[i] - normalized[i]) <=
                 1e-5F * (1 + std::abs(normalized[i])),
             "decode RMSNorm against CPU");
    CheckFloatRotation(rotated.Read(), normalized, dim, bits,
                       "LaunchRMSNormRotated dim " + std::to_string(dim));
  }
}

void TestBatchedNorm() {
  constexpr std::size_t dim = 5120;
  // 8 rows takes the cached verification kernel, 70 the generic one.
  for (const std::size_t batch : {1U, 8U, 70U}) {
    const auto x = Random(batch * dim, 40 + batch, 2.0F);
    const auto w = Random(dim, 41, 1.0F);
    const auto bits = RandomSigns(dim, 42);
    Device<float> dx(x), dw(w), plain(batch * dim), rotated(batch * dim);
    Device<std::uint16_t> bf16(batch * dim);
    Device<std::uint32_t> signs(bits);
    gufo::hip::LaunchBatchedRMSNorm(dx.get(), dw.get(), plain.get(), nullptr,
                                    batch, dim, 1e-6F);
    gufo::hip::LaunchBatchedRMSNormRotated(dx.get(), dw.get(), rotated.get(),
                                           bf16.get(), batch, dim, 1e-6F,
                                           signs.get());
    auto normalized = x;
    NormalizeRowsCpu(normalized, w);
    const auto unrotated = plain.Read();
    for (std::size_t i = 0; i < normalized.size(); ++i)
      Expect(std::abs(unrotated[i] - normalized[i]) <=
                 1e-5F * (1 + std::abs(normalized[i])),
             "batch RMSNorm against CPU");
    CheckFloatRotation(rotated.Read(), normalized, dim, bits,
                       "rotated F32 batch " + std::to_string(batch));
    const auto got_bf16 = bf16.Read();
    CheckRotation(
        normalized, dim, bits,
        [&](std::size_t i) {
          return std::bit_cast<float>(std::uint32_t(got_bf16[i]) << 16);
        },
        0x1p-8F, 0x1p-134F, "rotated BF16 batch " + std::to_string(batch));
  }
}

void TestQ8Norm() {
  constexpr std::size_t dim = 5120;
  for (const bool residual : {false, true}) {
    for (const std::size_t batch : {1U, 17U, 70U}) {
      const auto x = Random(batch * dim, 50 + batch, 2.0F);
      const auto r = Random(batch * dim, 51 + batch, 1.0F);
      const auto w = Random(dim, 52, 1.0F);
      const auto bits = RandomSigns(dim, 53);
      Device<float> dx(x), dr(r), dw(w), sum(batch * dim);
      Device<std::uint32_t> signs(bits);
      Device<std::uint8_t> q8(gufo::hip::QuantizedActivationBytes(batch, dim),
                              0xa5);
      auto added = x;
      if (residual) {
        for (std::size_t i = 0; i < added.size(); ++i)
          added[i] += r[i];
      }
      auto normed = added;
      NormalizeRowsCpu(normed, w);
      gufo::hip::LaunchBatchedFusedRMSNormRotateQuantizeQ8_1(
          dx.get(), residual ? dr.get() : nullptr, dw.get(),
          residual ? sum.get() : nullptr, q8.get(), batch, dim, 1e-6F,
          signs.get());
      const auto want = RotateRowsCpu(normed, dim, bits);
      Expect(gufo::test::Q8TilesMatchCpu(q8.Read(), want, batch, dim),
             "rotated RMSNorm Q8_1, batch " + std::to_string(batch) +
                 (residual ? " with residual" : ""));
      if (residual) {
        Expect(sum.Read() == added, "CPU residual sum output");
      }
    }
  }
}

void TestFp16Norm() {
  for (const std::size_t dim : {5120U, 6144U}) {
    constexpr std::size_t batch = 9;
    const auto x = Random(batch * dim, 60, 2.0F);
    const auto w = Random(dim, 61, 1.0F);
    const auto bits = RandomSigns(dim, 62);
    Device<float> dx(x), dw(w);
    Device<std::uint16_t> half(batch * dim);
    Device<std::uint32_t> signs(bits);
    gufo::hip::LaunchBatchedRMSNormRotatedFp16(dx.get(), dw.get(), half.get(),
                                               batch, dim, 1e-6F, signs.get(),
                                               nullptr);
    auto normalized = x;
    NormalizeRowsCpu(normalized, w);
    const auto got = half.Read();
    CheckRotation(
        normalized, dim, bits,
        [&](std::size_t i) {
          return __half2float(std::bit_cast<__half>(got[i]));
        },
        0x1p-11F, 0x1p-25F, "rotated F16 RMSNorm dim " + std::to_string(dim));
  }
}

// --- SwiGLU producers ------------------------------------------------------

void TestSwiGlu() {
  constexpr std::size_t k = 17408;
  for (const std::size_t batch : {1U, 5U, 33U}) {
    const std::size_t n = batch * k;
    const auto gate = Random(n, 70 + batch, 1.5F);
    const auto up = Random(n, 71 + batch, 1.0F);
    const auto bits = RandomSigns(k, 72);
    Device<float> dg(gate), du(up);
    Device<std::uint32_t> signs(bits);

    std::vector<float> activation(n);
    for (std::size_t i = 0; i < n; ++i)
      activation[i] = (gate[i] / (1 + std::exp(-gate[i]))) * up[i];
    const auto want_q8 = RotateRowsCpu(activation, k, bits);
    Device<std::uint8_t> q8(gufo::hip::QuantizedActivationBytes(batch, k),
                            0xa5);
    gufo::hip::LaunchBatchedFusedSwiGLURotateQuantizeQ8_1(
        dg.get(), du.get(), q8.get(), batch, k, signs.get());
    Expect(gufo::test::Q8TilesMatchCpu(q8.Read(), want_q8, batch, k),
           "rotated SwiGLU Q8_1, batch " + std::to_string(batch));

    Device<std::uint16_t> half(n);
    gufo::hip::LaunchBatchedSwiGLURotateFp16(dg.get(), du.get(), half.get(),
                                             batch, k, signs.get());
    const auto got = half.Read();
    CheckRotation(
        activation, k, bits,
        [&](std::size_t i) {
          return __half2float(std::bit_cast<__half>(got[i]));
        },
        0x1p-11F, 0x1p-25F,
        "rotated F16 SwiGLU batch " + std::to_string(batch));
  }
}

// --- SSM epilogue ----------------------------------------------------------

void TestSsmEpilogue() {
  constexpr std::uint32_t heads = 48;
  constexpr std::uint32_t val_dim = 128;
  constexpr std::size_t inner = heads * val_dim;
  for (const std::size_t batch : {1U, 19U}) {
    const auto raw = Random(batch * inner, 80 + batch, 1.0F);
    const auto norm = Random(val_dim, 81, 1.0F);
    const auto gate = Random(batch * inner, 82 + batch, 1.0F);
    const auto bits = RandomSigns(inner, 83);
    Device<float> draw(raw), dnorm(norm), dgate(gate);
    Device<std::uint32_t> signs(bits);
    auto values = raw;
    NormalizeRowsCpu(values, norm);
    for (std::size_t i = 0; i < values.size(); ++i)
      values[i] *= gate[i] / (1 + std::exp(-gate[i]));
    const auto want = RotateRowsCpu(values, inner, bits);
    Device<std::uint8_t> q8(gufo::hip::QuantizedActivationBytes(batch, inner),
                            0xa5);
    gufo::hip::LaunchBatchedFusedSSMPostNormGateQuantizeQ8_1(
        draw.get(), dnorm.get(), dgate.get(), q8.get(), batch, inner, heads,
        val_dim, nullptr, signs.get());
    Expect(gufo::test::Q8TilesMatchCpu(q8.Read(), want, batch, inner),
           "rotated SSM epilogue Q8_1, batch " + std::to_string(batch));
  }
}

}  // namespace

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::cout << "SKIP: no HIP device\n";
    return 77;
  }
  try {
    TestHelpers();
    TestStandalone();
    TestDecodeNorm();
    TestBatchedNorm();
    TestQ8Norm();
    TestFp16Norm();
    TestSwiGlu();
    TestSsmEpilogue();
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
  if (failures != 0) {
    std::cerr << failures << " rotation kernel check(s) failed\n";
    return 1;
  }
  std::cout << "qwen27b_rotation_kernels_test: all checks passed\n";
  return 0;
}
