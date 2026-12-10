// GGML decode, A8 prefill and fused epilogues against the CPU weight
// definition. Report A8 error against the F32 model and check the encoded
// operand arithmetic. Weight bytes are filled from a deterministic PRNG rather
// than from hand-set patterns: a wrong nibble order, scale-pair unpack or
// sign-mask index is only reliably caught when every field takes many distinct
// values.

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include "src/core/hip/hip_utils.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/core/quant/host_convert.hpp"
#include "src/kernels/rocm/gemm/prefill_formats.hpp"
#include "src/kernels/rocm/gemm/prefill_fp16.hpp"
#include "src/models/qwen/hip/ops.hpp"
#include "tests/core/dense_reference.hpp"
#include "tests/core/quant/q8_reference.hpp"
#include "tests/models/qwen/hip/support/device_buffer.hpp"

namespace {

constexpr std::size_t kK = 1024;

struct FormatCase {
  gufo::core::GgmlType type;
  const char* name;
};

const FormatCase kFormats[] = {
    {gufo::core::GgmlType::kQ5_0, "Q5_0"},
    {gufo::core::GgmlType::kQ5_1, "Q5_1"},
    {gufo::core::GgmlType::kQ8_K, "Q8_K"},
    {gufo::core::GgmlType::kQ4_K, "Q4_K"},
    {gufo::core::GgmlType::kQ5_K, "Q5_K"},
    {gufo::core::GgmlType::kQ6_K, "Q6_K"},
    {gufo::core::GgmlType::kQ3_K, "Q3_K"},
    {gufo::core::GgmlType::kIQ4_NL, "IQ4_NL"},
    {gufo::core::GgmlType::kIQ4_XS, "IQ4_XS"},
    {gufo::core::GgmlType::kIQ3_S, "IQ3_S"},
    {gufo::core::GgmlType::kQ8_0, "Q8_0"},
};

std::uint32_t NextRandom(std::uint32_t& state) {
  state ^= state << 13;
  state ^= state >> 17;
  state ^= state << 5;
  return state;
}

/// Fills a weight buffer with pseudo-random bytes. Half-precision scale fields
/// are overwritten with well-conditioned values so the comparison is not
/// dominated by denormals or infinities drawn from random bit patterns.
std::vector<std::uint8_t> MakeWeights(gufo::core::GgmlType type,
                                      std::size_t rows, std::size_t k,
                                      std::uint32_t seed) {
  const std::size_t row_bytes = gufo::quant::QuantizedRowBytes(type, k);
  std::vector<std::uint8_t> bytes(rows * row_bytes);
  std::uint32_t state = seed;
  for (auto& byte : bytes) {
    byte = static_cast<std::uint8_t>(NextRandom(state) & 0xFFU);
  }

  // fp16 values in [0.5, 1.0) keep every product comfortably in range.
  auto tame_half = [&](std::uint8_t* at) {
    const std::uint16_t bits =
        static_cast<std::uint16_t>(0x3800U | (NextRandom(state) & 0x03FFU));
    std::memcpy(at, &bits, sizeof(bits));
  };

  const std::size_t block_bytes = gufo::quant::QuantizedRowBytes(
      type, gufo::quant::QuantizedBlockElements(type));
  for (std::size_t off = 0; off < bytes.size(); off += block_bytes) {
    std::uint8_t* block = bytes.data() + off;
    switch (type) {
      case gufo::core::GgmlType::kQ8_K: {
        const float scale = 0.002F * (1 + NextRandom(state) % 100);
        std::memcpy(block, &scale, sizeof(scale));
        break;
      }
      case gufo::core::GgmlType::kQ5_1:
      case gufo::core::GgmlType::kQ4_K:
      case gufo::core::GgmlType::kQ5_K:
        tame_half(block);      // d
        tame_half(block + 2);  // dmin
        break;
      case gufo::core::GgmlType::kQ6_K:
        tame_half(block + 208);  // d is last
        break;
      case gufo::core::GgmlType::kQ3_K:
        tame_half(block + 108);  // d is last
        break;
      case gufo::core::GgmlType::kQ5_0:
      case gufo::core::GgmlType::kIQ4_NL:
      case gufo::core::GgmlType::kIQ4_XS:
      case gufo::core::GgmlType::kIQ3_S:
      case gufo::core::GgmlType::kQ8_0:
        tame_half(block);  // d is first
        break;
      default:
        break;
    }
  }
  return bytes;
}

bool g_failed = false;

void Report(const char* what, const char* format, double worst,
            double tolerance) {
  const bool ok = worst <= tolerance;
  std::cout << (ok ? "[ OK ] " : "[FAIL] ") << what << " " << format
            << " worst relative error " << worst << " (tolerance " << tolerance
            << ")\n";
  if (!ok) {
    g_failed = true;
  }
}

/// The decode GEMV dequantizes to fp32 and accumulates in fp32, so it must
/// track the CPU oracle to rounding.
void TestDecodeGemv(const FormatCase& format) {
  constexpr std::size_t kM = 64;
  const auto weights = MakeWeights(format.type, kM, kK, 0x5EED1234U);

  std::vector<float> x(kK);
  std::uint32_t state = 0xA5A5A5A5U;
  for (auto& value : x) {
    value = static_cast<float>(static_cast<int>(NextRandom(state) & 0xFFFFU) -
                               32768) /
            32768.0F;
  }

  void* d_w = nullptr;
  void* d_x = nullptr;
  void* d_y = nullptr;
  HIP_CHECK(hipMalloc(&d_w, weights.size()));
  HIP_CHECK(hipMalloc(&d_x, x.size() * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_y, kM * sizeof(float)));
  HIP_CHECK(
      hipMemcpy(d_w, weights.data(), weights.size(), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_x, x.data(), x.size() * sizeof(float),
                      hipMemcpyHostToDevice));

  gufo::hip::LaunchQ8KBlockGEMV(d_w, format.type, static_cast<float*>(d_x),
                                static_cast<float*>(d_y), kM, kK, nullptr);
  HIP_CHECK(hipDeviceSynchronize());

  std::vector<float> gpu(kM);
  HIP_CHECK(
      hipMemcpy(gpu.data(), d_y, kM * sizeof(float), hipMemcpyDeviceToHost));

  const std::size_t row_bytes = gufo::quant::QuantizedRowBytes(format.type, kK);
  std::vector<float> row_values(kK);
  double worst =
      std::ranges::all_of(gpu, [](float y) { return std::isfinite(y); })
          ? 0.0
          : std::numeric_limits<double>::infinity();
  for (std::size_t row = 0; row < kM; ++row) {
    const float expected = gufo::quant::Dot(
        format.type, weights.data() + (row * row_bytes), x, kK);
    // Normalize by the magnitude of the terms being summed, not by the result.
    // These dots are random-signed and cancel heavily, so |result| understates
    // the conditioning by orders of magnitude and would make the threshold a
    // measure of luck. Against sum|w_j x_j| the tolerance is a genuine bound on
    // per-term error, which is what actually distinguishes fp32 accumulation
    // noise from a mis-decoded field.
    gufo::quant::Dequantize(format.type, weights.data() + (row * row_bytes),
                            row_values.data(), kK);
    double magnitude = 0.0;
    for (std::size_t j = 0; j < kK; ++j) {
      magnitude += std::abs(static_cast<double>(row_values[j]) *
                            static_cast<double>(x[j]));
    }
    const double scale = std::max(1e-6, magnitude);
    worst = std::max(
        worst, std::abs(static_cast<double>(gpu[row] - expected)) / scale);
  }
  Report("decode GEMV", format.name, worst, 1e-6);

  HIP_CHECK(hipFree(d_w));
  HIP_CHECK(hipFree(d_x));
  HIP_CHECK(hipFree(d_y));
}

/// The prefill GEMM quantizes the activation to Q8_1 per 32 elements, so the
/// reference takes the device's codes and scales (checked against the CPU
/// values to half a code) before comparing.
void TestPrefillGemm(const FormatCase& format, std::size_t batch,
                     std::size_t kM = 128) {
  const auto weights = MakeWeights(format.type, kM, kK, 0x1BADB002U);

  std::vector<float> x(batch * kK);
  std::uint32_t state = 0xC0FFEEU;
  for (auto& value : x) {
    value = static_cast<float>(static_cast<int>(NextRandom(state) & 0xFFFFU) -
                               32768) /
            32768.0F;
  }

  void* d_w = nullptr;
  void* d_x = nullptr;
  void* d_q8 = nullptr;
  void* d_y = nullptr;
  const std::size_t act_bytes = gufo::hip::QuantizedActivationBytes(batch, kK);
  HIP_CHECK(hipMalloc(&d_w, weights.size()));
  HIP_CHECK(hipMalloc(&d_x, x.size() * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_q8, act_bytes));
  HIP_CHECK(hipMalloc(&d_y, batch * kM * sizeof(float)));
  HIP_CHECK(
      hipMemcpy(d_w, weights.data(), weights.size(), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_x, x.data(), x.size() * sizeof(float),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemset(d_y, 0, batch * kM * sizeof(float)));

  gufo::hip::LaunchQuantizeActivationQ8_1FromFp32(
      static_cast<const float*>(d_x), d_q8, batch, kK, nullptr);
  // The dot with the dequantized weight row uses the device's tiled Q8_1
  // activation (scale per token and 32-element block, codes in two K16
  // halves), so the GEMM is judged apart from the quantizer's tie rounding.
  std::vector<std::uint8_t> q8(act_bytes);
  HIP_CHECK(hipMemcpy(q8.data(), d_q8, act_bytes, hipMemcpyDeviceToHost));
  if (!gufo::test::Q8TilesMatchCpu(q8, x, batch, kK)) {
    std::cout << "[FAIL] prefill Q8_1 activation " << format.name
              << " differs from CPU by more than half a code\n";
    g_failed = true;
  }
  std::vector<float> x_requantized(x.size());
  for (std::size_t token = 0; token < batch; ++token) {
    for (std::size_t block = 0; block < kK / 32; ++block) {
      const std::uint8_t* tile =
          q8.data() + (token / 16 * (kK / 32) + block) * 576;
      float d = 0.0F;
      std::memcpy(&d, tile + 512 + 4 * (token % 16), sizeof(d));
      for (std::size_t j = 0; j < 32; ++j)
        x_requantized[token * kK + block * 32 + j] =
            d * static_cast<float>(static_cast<std::int8_t>(
                    tile[(j / 16) * 256 + (token % 16) * 16 + j % 16]));
    }
  }
  gufo::hip::LaunchBatchedQuantGEMMPreQuantized(
      format.type, d_w, d_q8, static_cast<float*>(d_y), batch, kM, kK, nullptr);
  HIP_CHECK(hipDeviceSynchronize());

  std::vector<float> gpu(batch * kM);
  HIP_CHECK(hipMemcpy(gpu.data(), d_y, gpu.size() * sizeof(float),
                      hipMemcpyDeviceToHost));

  const std::size_t row_bytes = gufo::quant::QuantizedRowBytes(format.type, kK);
  std::vector<float> row_values(kK);
  double worst =
      std::ranges::all_of(gpu, [](float y) { return std::isfinite(y); })
          ? 0.0
          : std::numeric_limits<double>::infinity();
  double f32_error = 0, f32_energy = 0;
  for (std::size_t row = 0; row < kM; ++row) {
    gufo::quant::Dequantize(format.type, weights.data() + (row * row_bytes),
                            row_values.data(), kK);
    for (std::size_t token = 0; token < batch; ++token) {
      double expected = 0.0, model_dot = 0.0, input_rounding = 0.0;
      double magnitude = 0.0;
      for (std::size_t j = 0; j < kK; ++j) {
        const double term =
            static_cast<double>(row_values[j]) *
            static_cast<double>(x_requantized[(token * kK) + j]);
        const double model_term = double(row_values[j]) * x[token * kK + j];
        model_dot += model_term;
        input_rounding += std::abs(model_term - term);
        expected += term;
        magnitude += std::abs(term);
      }
      const double difference = gpu[token * kM + row] - model_dot;
      f32_error += difference * difference;
      f32_energy += model_dot * model_dot;
      g_failed |= !(std::abs(difference) <=
                    input_rounding + 1e-6 * std::max(1e-6, magnitude));
      // See TestDecodeGemv: normalizing by sum|terms| rather than by |result|
      // keeps the threshold a bound on per-term error instead of a bound on how
      // much the sum happened to cancel.
      const double scale = std::max(1e-6, magnitude);
      worst = std::max(
          worst,
          std::abs(static_cast<double>(gpu[(token * kM) + row]) - expected) /
              scale);
    }
  }
  std::cout << format.name << " A8/F32 normalized RMSE "
            << std::sqrt(f32_error / std::max(f32_energy, 1e-30)) << "\n";
  Report(batch <= 8 ? "prefill GEMM (small batch)" : "prefill GEMM",
         format.name, worst, 1e-6);

  HIP_CHECK(hipFree(d_w));
  HIP_CHECK(hipFree(d_x));
  HIP_CHECK(hipFree(d_q8));
  HIP_CHECK(hipFree(d_y));
}

// A verification row must equal the AR row bit for bit: greedy draft output
// equal to AR is a definition check, not a byte-identity gate.
bool SameBits(float a, float b) {
  return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
}

/// Score scalar and batched projections: equal bits, then decoded CPU
/// weights.
void TestSmallBatchExactness(const FormatCase& format, std::size_t batch,
                             std::size_t rows = 64, std::size_t columns = kK) {
  const auto weights = MakeWeights(format.type, rows, columns, 0x2468ACE0U);

  std::vector<float> x(batch * columns);
  std::uint32_t state = 0x13579BDFU;
  for (auto& value : x) {
    const float unit =
        static_cast<float>(static_cast<int>(NextRandom(state) & 0xFFFFU) -
                           32768) /
        32768.0F;
    value = std::ldexp(unit, static_cast<int>(NextRandom(state) % 12U) - 6);
  }

  void* d_w = nullptr;
  void* d_x = nullptr;
  void* d_batched = nullptr;
  void* d_single = nullptr;
  HIP_CHECK(hipMalloc(&d_w, weights.size()));
  HIP_CHECK(hipMalloc(&d_x, x.size() * sizeof(float)));
  constexpr std::size_t guard_rows = 8;
  HIP_CHECK(hipMalloc(&d_batched, (batch + guard_rows) * rows * sizeof(float)));
  HIP_CHECK(
      hipMemset(d_batched, 0xA5, (batch + guard_rows) * rows * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_single, rows * sizeof(float)));
  HIP_CHECK(
      hipMemcpy(d_w, weights.data(), weights.size(), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_x, x.data(), x.size() * sizeof(float),
                      hipMemcpyHostToDevice));

  gufo::hip::LaunchBatchedQuantGEMMFp32(
      format.type, d_w, static_cast<const float*>(d_x),
      static_cast<float*>(d_batched), batch, rows, columns, nullptr);
  HIP_CHECK(hipDeviceSynchronize());
  std::vector<float> batched((batch + guard_rows) * rows);
  HIP_CHECK(hipMemcpy(batched.data(), d_batched, batched.size() * sizeof(float),
                      hipMemcpyDeviceToHost));

  std::size_t mismatches = 0;
  for (std::size_t index = batch * rows; index < batched.size(); ++index)
    mismatches += std::bit_cast<std::uint32_t>(batched[index]) != 0xA5A5A5A5U;
  std::vector<float> single(rows), decoded(columns);
  const auto row_bytes = gufo::quant::QuantizedRowBytes(format.type, columns);
  for (std::size_t token = 0; token < batch; ++token) {
    gufo::hip::LaunchQ8KBlockGEMV(
        d_w, format.type, static_cast<const float*>(d_x) + (token * columns),
        static_cast<float*>(d_single), rows, columns, nullptr);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(single.data(), d_single, rows * sizeof(float),
                        hipMemcpyDeviceToHost));
    for (std::size_t row = 0; row < rows; ++row) {
      const float actual = batched[(token * rows) + row];
      // A verification row is the AR row: equal bits, then the F32 bound.
      mismatches += !SameBits(single[row], actual) ||
                    !gufo::test::Q8DotMatchesCpu(
                        format.type, weights.data() + row * row_bytes,
                        std::span(x).subspan(token * columns, columns), decoded,
                        single[row], actual, row, rows, token);
    }
  }

  std::cout << (mismatches == 0 ? "[ OK ] " : "[FAIL] ") << "batch " << batch
            << " vs F32 CPU " << format.name << " mismatches " << mismatches
            << " of " << (batch * rows) << "\n";
  if (mismatches != 0) {
    g_failed = true;
  }

  HIP_CHECK(hipFree(d_w));
  HIP_CHECK(hipFree(d_x));
  HIP_CHECK(hipFree(d_batched));
  HIP_CHECK(hipFree(d_single));
}

// AR and verification use the same F32 FFN definition.
// Check separate and packed gate/up rows, including mixed quantization
// formats, two distinct inputs and incomplete row groups.
void TestFusedSwiGLU(gufo::core::GgmlType gate_type,
                     gufo::core::GgmlType up_type, std::size_t rows,
                     std::size_t columns) {
  using gufo::test::DeviceBuffer;
  constexpr std::size_t batch = 2;
  const auto gate_weights = MakeWeights(gate_type, rows, columns, 0x5EED1234U);
  const auto up_weights = MakeWeights(up_type, rows, columns, 0xA5A5A5A5U);
  const DeviceBuffer<std::uint8_t> gate(gate_weights), up(up_weights);
  std::vector<float> x(batch * columns);
  std::uint32_t state = 0x13579BDFU;
  for (auto& value : x) {
    value = static_cast<float>(static_cast<int>(NextRandom(state) & 0xFFFFU) -
                               32768) *
            0.000001F;
  }
  const DeviceBuffer<float> input(x);
  DeviceBuffer<float> fused(batch * rows), gate_out(batch * rows),
      up_out(batch * rows), split(batch * rows);
  HIP_CHECK(hipMemset(fused.data(), 0xFF, batch * rows * sizeof(float)));
  HIP_CHECK(hipMemset(split.data(), 0xFF, batch * rows * sizeof(float)));
  for (std::size_t token = 0; token < batch; ++token) {
    gufo::hip::LaunchFusedSwiGLUGEMV(gate.data(), gate_type, up.data(), up_type,
                                     input.data() + token * columns,
                                     fused.data() + token * rows, rows, columns,
                                     nullptr);
  }
  gufo::hip::LaunchBatchedQuantGEMMFp32(gate_type, gate.data(), input.data(),
                                        gate_out.data(), batch, rows, columns,
                                        nullptr);
  gufo::hip::LaunchBatchedQuantGEMMFp32(up_type, up.data(), input.data(),
                                        up_out.data(), batch, rows, columns,
                                        nullptr);
  gufo::hip::LaunchBatchedSwiGLUActivation(gate_out.data(), up_out.data(),
                                           split.data(), nullptr, batch * rows,
                                           nullptr);
  HIP_CHECK(hipDeviceSynchronize());
  const auto actual = fused.CopyToHost();
  const auto expected = split.CopyToHost();
  const auto gate_values = gate_out.CopyToHost();
  const auto up_values = up_out.CopyToHost();
  std::vector<float> packed_values(2 * batch * rows);
  for (std::size_t token = 0; token < batch; ++token) {
    std::copy_n(gate_values.data() + token * rows, rows,
                packed_values.data() + 2 * token * rows);
    std::copy_n(up_values.data() + token * rows, rows,
                packed_values.data() + (2 * token + 1) * rows);
  }
  const DeviceBuffer<float> packed_input(packed_values);
  DeviceBuffer<float> packed_output(batch * rows);
  HIP_CHECK(
      hipMemset(packed_output.data(), 0xFF, batch * rows * sizeof(float)));
  gufo::hip::LaunchPackedSwiGLUActivation(
      packed_input.data(), packed_output.data(), batch, rows, nullptr);
  HIP_CHECK(hipDeviceSynchronize());
  const auto packed = packed_output.CopyToHost();
  std::size_t mismatches = 0;
  std::vector<float> decoded(columns);
  const auto gate_bytes = gufo::quant::QuantizedRowBytes(gate_type, columns),
             up_bytes = gufo::quant::QuantizedRowBytes(up_type, columns);
  for (std::size_t index = 0; index < actual.size(); ++index) {
    if (!SameBits(actual[index], expected[index]) ||
        !SameBits(actual[index], packed[index])) {
      ++mismatches;
      continue;
    }
    {
      const auto row = index % rows, token = index / rows;
      const auto input_row = std::span(x).subspan(token * columns, columns);
      const auto gate_ref = gufo::test::Q8CpuDot(
          gate_type, gate_weights.data() + row * gate_bytes, input_row,
          decoded);
      const auto up_ref = gufo::test::Q8CpuDot(
          up_type, up_weights.data() + row * up_bytes, input_row, decoded);
      const auto cpu = gufo::test::Q8SwiGLU(gate_ref, up_ref);
      mismatches += !cpu.Covers(actual[index]) ||
                    !cpu.Covers(expected[index]) || !cpu.Covers(packed[index]);
    }
  }
  std::cout << (mismatches == 0 ? "[ OK ] " : "[FAIL] ")
            << "fused/packed SwiGLU vs verification "
            << gufo::core::ToString(gate_type) << "/"
            << gufo::core::ToString(up_type) << " " << rows << "x" << columns
            << ": " << mismatches << " of " << actual.size() << " differ\n";
  g_failed |= mismatches != 0;
}

// Concurrent fused projections must retain the scalar FFN result for each
// independent input, including the final incomplete output-row group.
void TestPackedProjectionSwiGLU(const FormatCase& format) {
  using gufo::test::DeviceBuffer;
  constexpr std::size_t rows = 17408;
  constexpr std::size_t columns = 5120;
  constexpr std::size_t max_batch = 64;
  const auto host_weights =
      MakeWeights(format.type, 2 * rows, columns, 0x627A1234U);
  const DeviceBuffer<std::uint8_t> weights(host_weights);
  std::vector<float> x(max_batch * columns);
  std::uint32_t state = 0x4712BDFU;
  for (auto& value : x) {
    value = static_cast<float>(static_cast<int>(NextRandom(state) & 0xFFFFU) -
                               32768) *
            0.000001F;
  }
  const DeviceBuffer<float> input(x);
  DeviceBuffer<float> scalar(max_batch * rows), batched(max_batch * rows);
  for (std::size_t token = 0; token < max_batch; ++token) {
    gufo::hip::LaunchFusedSwiGLUGEMV(
        weights.data(), format.type, weights.data() + host_weights.size() / 2,
        format.type, input.data() + token * columns,
        scalar.data() + token * rows, rows, columns, nullptr);
  }
  const auto expected = scalar.CopyToHost();
  const auto row_bytes = gufo::quant::QuantizedRowBytes(format.type, columns);
  std::vector<float> decoded(columns);
  for (const std::size_t batch : {14U, 16U, 32U, 48U, 64U}) {
    HIP_CHECK(
        hipMemset(batched.data(), 0xFF, max_batch * rows * sizeof(float)));
    const bool launched = gufo::hip::ggml::TryPackedSwiGlu(
        format.type, weights.data(), input.data(), batched.data(), batch, rows,
        columns, nullptr);
    const auto actual = batched.CopyToHost();
    std::size_t mismatches = 0;
    for (std::size_t index = 0; index < batch * rows; ++index) {
      const auto row = index % rows, token = index / rows;
      if (!std::isfinite(actual[index]) || !std::isfinite(expected[index]) ||
          !SameBits(actual[index], expected[index])) {
        ++mismatches;
        continue;
      }
      if (actual[index] == expected[index] && row && row + 1 < rows &&
          row % 256 != token % 256)
        continue;
      const auto input = std::span(x).subspan(token * columns, columns);
      const auto gate = gufo::test::Q8CpuDot(
          format.type, host_weights.data() + row * row_bytes, input, decoded);
      const auto up = gufo::test::Q8CpuDot(
          format.type, host_weights.data() + (rows + row) * row_bytes, input,
          decoded);
      const auto cpu = gufo::test::Q8SwiGLU(gate, up);
      mismatches += !cpu.Covers(actual[index]) || !cpu.Covers(expected[index]);
    }
    std::cout << (launched && mismatches == 0 ? "[ OK ] " : "[FAIL] ")
              << "packed projection/SwiGLU batch " << batch << " "
              << format.name << ": " << mismatches << " of " << batch * rows
              << " differ\n";
    g_failed |= !launched || mismatches != 0;
  }
}

// FP16 WMMA rounds both stored operands before forming an F32 dot. Use the
// F32 model dot as centre and include the actual operand rounding in its bound.
gufo::test::Q8Reference HalfDot(gufo::core::GgmlType type, const void* w,
                                std::span<const float> x,
                                std::span<float> decoded) {
  auto ref = gufo::test::Q8CpuDot(type, w, x, decoded);
  const auto half = [](float value) {
    return gufo::quant::Fp16ToFloat(gufo::quant::FloatToHalfRne(value));
  };
  for (std::size_t j = 0; j < x.size(); ++j)
    ref.error += std::abs(double(half(decoded[j])) * half(x[j]) -
                          double(decoded[j]) * x[j]);
  return ref;
}

template<class T, class Oracle>
bool CheckEpilogue(const std::vector<T>& candidate,
                   const std::vector<T>& separate, std::size_t rows,
                   Oracle oracle) {
  for (std::size_t i = 0; i < candidate.size(); ++i) {
    const auto to_float = [](T value) {
      if constexpr (std::is_same_v<T, std::uint16_t>)
        return gufo::quant::Fp16ToFloat(value);
      else
        return value;
    };
    const float a = to_float(candidate[i]), b = to_float(separate[i]);
    if (!std::isfinite(a) || !std::isfinite(b))
      return false;
    const auto r = i % rows, t = i / rows;
    if (a == b && r != 0 && r + 1 < rows && r % 256 != t % 256)
      continue;
    auto ref = oracle(t, r);
    if constexpr (std::is_same_v<T, std::uint16_t>)
      ref.error += 0x1p-11 * (std::abs(ref.value) + ref.error) + 0x1p-25;
    if (!ref.Covers(a) || !ref.Covers(b))
      return false;
  }
  return true;
}

// Fragment-major FP16 rows (gemm/half_fragments.hpp) back to row-major.
std::vector<std::uint16_t> FromFragments(
    const gufo::test::DeviceBuffer<std::uint16_t>& fragments, std::size_t rows,
    std::size_t k) {
  const auto bits = fragments.CopyToHost();
  std::vector<std::uint16_t> out(rows * k);
  for (std::size_t r = 0; r < rows; ++r)
    for (std::size_t c = 0; c < k; ++c)
      out[r * k + c] = bits[gufo::hip::HalfFragmentOffset(r, c, k)];
  return out;
}

// Compare against independently decoded weights and FP64 dot products, not
// against the quantized activation that the implementation itself produces.
// Every format shares this test; large and ragged tiles exercise both stores.
// Fragment-major tokens (every layout-selected instance) must reproduce the
// row-major results bit for bit: same operands, same K16 order.
void TestFp16Prefill(const FormatCase& format, std::size_t rows,
                     std::size_t batch) {
  using gufo::test::DeviceBuffer;
  const auto weights = MakeWeights(format.type, rows, kK, 0x821314U);
  std::uint32_t state = 0x726135U;
  const auto value = [&] {
    return std::bit_cast<float>((NextRandom(state) & 0x807FFFFFU) |
                                0x3C000000U);
  };
  std::vector<float> x(batch * kK), gate(batch * rows);
  for (float& item : x)
    item = value();
  for (float& item : gate)
    item = value() * 32.0F;
  DeviceBuffer<std::uint8_t> d_weights(weights);
  DeviceBuffer<float> d_x(x), d_gate(gate), d_half_y(batch * rows),
      d_a8_y(batch * rows);
  DeviceBuffer<std::uint16_t> d_half_x(batch * kK);
  DeviceBuffer<std::uint8_t> d_q8(
      gufo::hip::QuantizedActivationBytes(batch, kK));
  gufo::hip::LaunchFloatToFp16(d_x.data(), d_half_x.data(), x.size(), nullptr);
  gufo::hip::LaunchBatchedQuantGEMMFp16(format.type, d_weights.data(),
                                        d_half_x.data(), d_half_y.data(), batch,
                                        rows, kK, nullptr);
  gufo::hip::LaunchQuantizeActivationQ8_1FromFp32(d_x.data(), d_q8.data(),
                                                  batch, kK, nullptr);
  gufo::hip::LaunchBatchedQuantGEMMPreQuantized(format.type, d_weights.data(),
                                                d_q8.data(), d_a8_y.data(),
                                                batch, rows, kK, nullptr);
  const auto actual = d_half_y.CopyToHost();
  const auto a8 = d_a8_y.CopyToHost();
  bool passed = std::ranges::all_of(
      actual, [](float item) { return std::isfinite(item); });
  double half_error = 0.0, a8_error = 0.0, half_max = 0.0, a8_max = 0.0;
  std::vector<float> decoded(kK);
  const std::size_t row_bytes = gufo::quant::QuantizedRowBytes(format.type, kK);
  for (std::size_t sample = 0; sample < 256; ++sample) {
    const std::size_t row = (sample * 137 + 17) % rows;
    const std::size_t token = (sample * 61 + 7) % batch;
    gufo::quant::Dequantize(format.type, weights.data() + row * row_bytes,
                            decoded.data(), kK);
    double expected = 0.0;
    for (std::size_t j = 0; j < kK; ++j)
      expected += static_cast<double>(decoded[j]) * x[token * kK + j];
    const double error_half = actual[token * rows + row] - expected;
    const double error_a8 = a8[token * rows + row] - expected;
    half_error += error_half * error_half;
    a8_error += error_a8 * error_a8;
    half_max = std::max(half_max, std::abs(error_half));
    a8_max = std::max(a8_max, std::abs(error_a8));
  }
  passed &= half_error < a8_error * 0.25 && half_max < a8_max;

  // The residual must be added after the complete dot product, including
  // when the output reuses the live residual buffer.
  DeviceBuffer<float> d_residual(gate), d_residual_expected(batch * rows);
  gufo::hip::LaunchBatchedResidualAdd(d_gate.data(), d_half_y.data(),
                                      d_residual_expected.data(), batch, rows,
                                      nullptr);
  gufo::hip::LaunchBatchedQuantGEMMResidualFp16(
      format.type, d_weights.data(), d_half_x.data(), d_residual.data(), batch,
      rows, kK, nullptr);
  const auto residual = d_residual.CopyToHost();
  const auto residual_expected = d_residual_expected.CopyToHost();
  const auto projection = [&](std::span<const float> input, std::size_t t,
                              std::size_t r) {
    return HalfDot(format.type, weights.data() + r * row_bytes,
                   input.subspan(t * kK, kK), decoded);
  };
  passed &=
      CheckEpilogue(residual, residual_expected, rows, [&](auto t, auto r) {
        auto dot = projection(x, t, r);
        dot.value += gate[t * rows + r];
        dot.error += 0x1p-23 * (std::abs(dot.value) + dot.error);
        return dot;
      });
  using gufo::hip::HalfLayout;
  DeviceBuffer<std::uint16_t> d_frag_x(gufo::hip::HalfFragmentBytes(batch, kK) /
                                       2);
  gufo::hip::LaunchFloatToHalfFragments(d_x.data(), d_frag_x.data(), batch, kK,
                                        nullptr);
  passed &= FromFragments(d_frag_x, batch, kK) == d_half_x.CopyToHost();
  {
    DeviceBuffer<float> d_frag_y(batch * rows), d_frag_residual(gate);
    gufo::hip::LaunchBatchedQuantGEMMFp16(
        format.type, d_weights.data(), d_frag_x.data(), d_frag_y.data(), batch,
        rows, kK, nullptr, HalfLayout::kFragments);
    gufo::hip::LaunchBatchedQuantGEMMResidualFp16(
        format.type, d_weights.data(), d_frag_x.data(), d_frag_residual.data(),
        batch, rows, kK, nullptr, HalfLayout::kFragments);
    passed &= d_frag_y.CopyToHost() == actual &&
              d_frag_residual.CopyToHost() == residual;
  }

  if (rows >= 4096) {
    // This is the production alias epoch: the up buffer holds the half
    // activation after the up projection, while the norm input stays live.
    DeviceBuffer<float> d_activation(batch * rows), d_up_storage(batch * rows);
    DeviceBuffer<std::uint16_t> d_expected(batch * rows);
    gufo::hip::LaunchBatchedSwiGLUActivation(d_gate.data(), d_half_y.data(),
                                             d_activation.data(), nullptr,
                                             batch * rows, nullptr);
    gufo::hip::LaunchFloatToFp16(d_activation.data(), d_expected.data(),
                                 batch * rows, nullptr);
    gufo::hip::LaunchBatchedQuantGEMMSwiGLUFp16(
        format.type, d_weights.data(), d_half_x.data(), d_gate.data(),
        d_up_storage.data(), batch, rows, kK, nullptr);
    std::vector<std::uint16_t> fused(batch * rows);
    HIP_CHECK(hipMemcpy(fused.data(), d_up_storage.data(),
                        fused.size() * sizeof(std::uint16_t),
                        hipMemcpyDeviceToHost));
    passed &= CheckEpilogue(fused, d_expected.CopyToHost(), rows,
                            [&](auto t, auto r) {
                              return gufo::test::Q8SwiGLU(
                                  {gate[t * rows + r], 0}, projection(x, t, r));
                            });
    passed &= std::ranges::all_of(
        fused, [](std::uint16_t bits) { return (bits & 0x7C00U) != 0x7C00U; });
    if (rows % 16 == 0) {
      DeviceBuffer<std::uint16_t> d_frag_fused(
          gufo::hip::HalfFragmentBytes(batch, rows) / 2);
      gufo::hip::LaunchBatchedQuantGEMMSwiGLUFp16(
          format.type, d_weights.data(), d_frag_x.data(), d_gate.data(),
          d_frag_fused.data(), batch, rows, kK, nullptr,
          HalfLayout::kFragments);
      passed &= FromFragments(d_frag_fused, batch, rows) == fused;
    }

    // Independent gate and up matrices catch swapped fragments. Compare the
    // paired kernel with two standalone projections and the activation.
    // Synthetic block scales are much larger than model weights; bound both
    // projections so their product remains representable in FP16.
    auto paired_input = x;
    for (float& item : paired_input)
      item *= 0.03125F;
    d_x.CopyFrom(paired_input);
    gufo::hip::LaunchFloatToFp16(d_x.data(), d_half_x.data(), x.size(),
                                 nullptr);
    gufo::hip::LaunchBatchedQuantGEMMFp16(format.type, d_weights.data(),
                                          d_half_x.data(), d_half_y.data(),
                                          batch, rows, kK, nullptr);
    const auto host_gate = MakeWeights(format.type, rows, kK, 0x173841U);
    DeviceBuffer<std::uint8_t> d_gate_weights(host_gate);
    gufo::hip::LaunchBatchedQuantGEMMFp16(format.type, d_gate_weights.data(),
                                          d_half_x.data(), d_gate.data(), batch,
                                          rows, kK, nullptr);
    gufo::hip::LaunchBatchedSwiGLUActivation(d_gate.data(), d_half_y.data(),
                                             d_activation.data(), nullptr,
                                             batch * rows, nullptr);
    gufo::hip::LaunchFloatToFp16(d_activation.data(), d_expected.data(),
                                 batch * rows, nullptr);
    gufo::hip::LaunchFloatToHalfFragments(d_x.data(), d_frag_x.data(), batch,
                                          kK, nullptr);
    DeviceBuffer<std::uint16_t> d_paired(
        gufo::hip::HalfFragmentBytes(batch, rows) / 2);
    const bool paired = gufo::hip::TryLaunchBatchedDualQuantGEMMSwiGLUFp16(
        format.type, format.type, d_gate_weights.data(), d_weights.data(),
        d_frag_x.data(), d_paired.data(), batch, rows, kK, nullptr);
    // Fragment-major output rows need whole K16 operands.
    const bool supported = (format.type == gufo::core::GgmlType::kQ4_K ||
                            format.type == gufo::core::GgmlType::kQ5_K ||
                            format.type == gufo::core::GgmlType::kQ6_K ||
                            format.type == gufo::core::GgmlType::kIQ4_XS) &&
                           rows % 16 == 0;
    passed &= paired == supported;
    if (paired) {
      fused = FromFragments(d_paired, batch, rows);
      passed &= CheckEpilogue(
          fused, d_expected.CopyToHost(), rows, [&](auto t, auto r) {
            const auto in = std::span(paired_input).subspan(t * kK, kK);
            return gufo::test::Q8SwiGLU(
                HalfDot(format.type, host_gate.data() + r * row_bytes, in,
                        decoded),
                projection(paired_input, t, r));
          });
      passed &= std::ranges::all_of(fused, [](std::uint16_t bits) {
        return (bits & 0x7C00U) != 0x7C00U;
      });
    }
  }
  std::cout << (passed ? "[ OK ] " : "[FAIL] ") << "FP16 prefill "
            << format.name << " " << rows << "x" << kK << " batch=" << batch
            << " FP64 RMSE ratio=" << std::sqrt(half_error / a8_error) << '\n';
  g_failed |= !passed;
}

void TestFp16MixedPair(gufo::core::GgmlType gate_type,
                       gufo::core::GgmlType up_type, std::size_t rows,
                       std::size_t batch) {
  using gufo::test::DeviceBuffer;
  constexpr std::size_t kK = 768;
  std::uint32_t state = 0x493578U;
  std::vector<float> input(batch * kK);
  // Match the bounded inputs used by the same-format fusion test: synthetic
  // quantization scales are much larger than the checkpoint's scales.
  for (float& item : input)
    item =
        std::bit_cast<float>((NextRandom(state) & 0x807FFFFFU) | 0x3C000000U) *
        0.03125F;
  const auto host_gate = MakeWeights(gate_type, rows, kK, 0x173841U),
             host_up = MakeWeights(up_type, rows, kK, 0x639482U);
  DeviceBuffer<std::uint8_t> gate_weights(host_gate), up_weights(host_up);
  DeviceBuffer<float> x(input), gate(batch * rows), up(batch * rows),
      activation(batch * rows), output(batch * rows);
  DeviceBuffer<std::uint16_t> half_x(input.size()), expected(batch * rows);
  gufo::hip::LaunchFloatToFp16(x.data(), half_x.data(), input.size(), nullptr);
  gufo::hip::LaunchBatchedQuantGEMMFp16(gate_type, gate_weights.data(),
                                        half_x.data(), gate.data(), batch, rows,
                                        kK, nullptr);
  gufo::hip::LaunchBatchedQuantGEMMFp16(up_type, up_weights.data(),
                                        half_x.data(), up.data(), batch, rows,
                                        kK, nullptr);
  gufo::hip::LaunchBatchedSwiGLUActivation(gate.data(), up.data(),
                                           activation.data(), nullptr,
                                           batch * rows, nullptr);
  gufo::hip::LaunchFloatToFp16(activation.data(), expected.data(), batch * rows,
                               nullptr);
  DeviceBuffer<std::uint16_t> fragments(
      gufo::hip::HalfFragmentBytes(batch, kK) / 2),
      paired(gufo::hip::HalfFragmentBytes(batch, rows) / 2);
  gufo::hip::LaunchFloatToHalfFragments(x.data(), fragments.data(), batch, kK,
                                        nullptr);
  bool passed = gufo::hip::TryLaunchBatchedDualQuantGEMMSwiGLUFp16(
      gate_type, up_type, gate_weights.data(), up_weights.data(),
      fragments.data(), paired.data(), batch, rows, kK, nullptr);
  // A fragment-major output needs whole 16-row operands; other widths are
  // refused rather than overlapping the next fragment.
  passed &= !gufo::hip::TryLaunchBatchedDualQuantGEMMSwiGLUFp16(
      gate_type, up_type, gate_weights.data(), up_weights.data(),
      fragments.data(), paired.data(), batch, rows - 9, kK, nullptr);
  const auto actual = FromFragments(paired, batch, rows);
  const auto reference = expected.CopyToHost();
  std::vector<float> decoded(kK);
  const auto gate_bytes = gufo::quant::QuantizedRowBytes(gate_type, kK);
  const auto up_bytes = gufo::quant::QuantizedRowBytes(up_type, kK);
  passed &= CheckEpilogue(actual, reference, rows, [&](auto t, auto r) {
    const auto in = std::span(input).subspan(t * kK, kK);
    return gufo::test::Q8SwiGLU(
        HalfDot(gate_type, host_gate.data() + r * gate_bytes, in, decoded),
        HalfDot(up_type, host_up.data() + r * up_bytes, in, decoded));
  });
  std::cout << (passed ? "[ OK ] " : "[FAIL] ")
            << "FP16 mixed gate/up vs F32 CPU " << static_cast<int>(gate_type)
            << "/" << static_cast<int>(up_type) << " rows=" << rows
            << " batch=" << batch << '\n';
  g_failed |= !passed;
}

void TestFp16Norm() {
  using gufo::test::DeviceBuffer;
  // A full chunk exposes rare FP16 ties affected by contracting the first
  // two squared values in a different order.
  constexpr std::size_t dim = 5120, batch = 2048, elements = batch * dim;
  std::uint32_t state = 0x764203U;
  const auto value = [&] {
    return std::bit_cast<float>((NextRandom(state) & 0x807FFFFFU) |
                                0x3F000000U);
  };
  std::vector<float> input(elements), residual(elements), weight(dim);
  for (float& item : input)
    item = value();
  for (float& item : residual)
    item = value();
  for (float& item : weight)
    item = value();
  DeviceBuffer<float> d_input(input), d_residual(residual), d_weight(weight);
  DeviceBuffer<std::uint16_t> d_actual(elements), d_fragments(elements);
  for (bool add_residual : {false, true}) {
    d_input.CopyFrom(input);
    gufo::hip::LaunchBatchedRMSNormFp16(
        d_input.data(), add_residual ? d_residual.data() : nullptr,
        d_weight.data(), add_residual ? d_input.data() : nullptr,
        d_actual.data(), batch, dim, 1e-6F, nullptr);
    const auto actual = d_actual.CopyToHost();
    // The fragment-major store holds the same values. With the residual the
    // input now holds the sums, so normalize them without a residual.
    gufo::hip::LaunchBatchedRMSNormFp16(
        d_input.data(), nullptr, d_weight.data(), nullptr, d_fragments.data(),
        batch, dim, 1e-6F, nullptr, nullptr, gufo::hip::HalfLayout::kFragments);
    auto sums = input;
    if (add_residual)
      for (std::size_t i = 0; i < elements; ++i)
        sums[i] += residual[i];
    bool passed = !add_residual || d_input.CopyToHost() == sums;
    passed &= FromFragments(d_fragments, batch, dim) == actual;
    for (std::size_t t = 0; t < batch; ++t) {
      const auto row = std::span(sums).subspan(t * dim, dim);
      const float inv = gufo::test::ProjectionInvRms(row, 1e-6F);
      for (std::size_t j = 0; j < dim; ++j) {
        const float ref = row[j] * inv * weight[j];
        const float got = gufo::quant::Fp16ToFloat(actual[t * dim + j]);
        // F16 rounding plus the two F32 RMS reductions.
        passed &= std::abs(got - ref) <=
                  std::abs(ref) * (0x1p-11F + 0x1p-17F) + 0x1p-25F;
      }
    }
    std::cout << (passed ? "[ OK ] " : "[FAIL] ")
              << "FP16 norm/residual rounding, residual=" << add_residual
              << '\n';
    g_failed |= !passed;
  }
}

// Grouped verification launches serve 9-64 rows at once and mask the rows
// missing from the final group. Decode and verification are compared to F32,
// and stores must stay inside the batch. One weight matrix per shape
// serves every width.
void TestGroupedVerification(const FormatCase& format, std::size_t rows,
                             std::size_t columns, std::size_t first,
                             std::size_t last) {
  using gufo::test::DeviceBuffer;
  constexpr std::size_t kMaxBatch = 64;
  constexpr std::size_t kGuardRows = 4;
  const auto host_weights =
      MakeWeights(format.type, rows, columns, 0x51C0FFEEU);
  const DeviceBuffer<std::uint8_t> weights(host_weights);
  const auto row_bytes = gufo::quant::QuantizedRowBytes(format.type, columns);
  std::vector<float> decoded(columns);
  std::vector<float> x(kMaxBatch * columns);
  std::uint32_t state = 0x2468BDF1U;
  for (auto& value : x) {
    const float unit =
        static_cast<float>(static_cast<int>(NextRandom(state) & 0xFFFFU) -
                           32768) /
        32768.0F;
    value = std::ldexp(unit, static_cast<int>(NextRandom(state) % 12U) - 6);
  }
  const DeviceBuffer<float> input(x);
  DeviceBuffer<float> single(kMaxBatch * rows),
      batched((kMaxBatch + kGuardRows) * rows);
  for (std::size_t token = 0; token < kMaxBatch; ++token) {
    gufo::hip::LaunchQ8KBlockGEMV(
        weights.data(), format.type, input.data() + token * columns,
        single.data() + token * rows, rows, columns, nullptr);
  }
  const auto expected = single.CopyToHost();
  std::size_t failures = 0;
  for (std::size_t batch = first; batch <= last; ++batch) {
    HIP_CHECK(hipMemset(batched.data(), 0xA5,
                        (kMaxBatch + kGuardRows) * rows * sizeof(float)));
    gufo::hip::LaunchBatchedQuantGEMMFp32(format.type, weights.data(),
                                          input.data(), batched.data(), batch,
                                          rows, columns, nullptr);
    const auto actual = batched.CopyToHost();
    std::size_t mismatches = 0;
    for (std::size_t index = 0; index < batch * rows; ++index) {
      const auto row = index % rows, token = index / rows;
      mismatches += !SameBits(actual[index], expected[index]) ||
                    !gufo::test::Q8DotMatchesCpu(
                        format.type, host_weights.data() + row * row_bytes,
                        std::span(x).subspan(token * columns, columns), decoded,
                        actual[index], expected[index], row, rows, token);
    }
    for (std::size_t index = batch * rows; index < actual.size(); ++index)
      mismatches += std::bit_cast<std::uint32_t>(actual[index]) != 0xA5A5A5A5U;
    if (mismatches != 0) {
      std::cout << "[FAIL] grouped verification " << format.name << " " << rows
                << "x" << columns << " batch " << batch << ": " << mismatches
                << " differ\n";
      ++failures;
    }
  }
  std::cout << (failures == 0 ? "[ OK ] " : "[FAIL] ")
            << "grouped verification " << format.name << " " << rows << "x"
            << columns << " batches " << first << "-" << last
            << " vs F32 CPU\n";
  g_failed |= failures != 0;
}

void TestGroupedVerificationShapes() {
  using Type = gufo::core::GgmlType;
  const FormatCase q6{Type::kQ6_K, "Q6_K"};
  const FormatCase q5{Type::kQ5_K, "Q5_K"};
  // Attention, SSM and individual FFN projections at nine to sixteen rows.
  for (const auto& format : {FormatCase{Type::kQ4_K, "Q4_K"}, q5,
                             FormatCase{Type::kIQ4_XS, "IQ4_XS"}, q6}) {
    for (const auto& [rows, columns] :
         {std::pair{std::size_t{6144}, std::size_t{5120}},
          std::pair{std::size_t{10240}, std::size_t{5120}},
          std::pair{std::size_t{17408}, std::size_t{5120}},
          std::pair{std::size_t{5120}, std::size_t{6144}}}) {
      TestGroupedVerification(format, rows, columns, 9, 16);
    }
    if (format.type != Type::kQ6_K)
      TestGroupedVerification(format, 12288, 5120, 9, 16);
  }
  // Q6_K FFNs replace their eight-row split at nine to sixteen rows.
  TestGroupedVerification(q6, 34816, 5120, 9, 16);
  TestGroupedVerification(q6, 5120, 17408, 9, 16);
  // Every verification width, with one to four groups.
  TestGroupedVerification(q6, 12288, 5120, 9, 64);
  TestGroupedVerification(q6, 1024, 5120, 9, 64);
  TestGroupedVerification(q5, 1024, 5120, 9, 64);
}

void TestRaggedFfnProjections() {
  const FormatCase format{gufo::core::GgmlType::kIQ4_XS, "IQ4_XS"};
  for (const auto rows : {17408U, 34816U})
    TestSmallBatchExactness(format, 5, rows, 5120);
  TestSmallBatchExactness(format, 5, 5120, 17408);
}

}  // namespace

int main(int argc, char** argv) {
  // Flush every line, so a killed run keeps the earlier results.
  std::cout << std::unitbuf;
  const FormatCase q4{gufo::core::GgmlType::kQ4_K, "Q4_K"};
  if (argc == 2 && std::string_view(argv[1]) == "--verify-projections") {
    TestDecodeGemv(q4);
    TestDecodeGemv({gufo::core::GgmlType::kIQ4_XS, "IQ4_XS"});
    TestRaggedFfnProjections();
    for (const auto batch : {4U, 8U}) {
      for (const auto rows : {17408U, 34816U})
        TestSmallBatchExactness(q4, batch, rows, 5120);
      TestSmallBatchExactness(q4, batch, 5120, 17408);
    }
    TestSmallBatchExactness(q4, 3, 17408, 5120);
    return g_failed ? 1 : 0;
  }
  TestFp16Norm();
  for (const auto& format : kFormats) {
    if (gufo::hip::detail::HalfPrefillRecipe(format.type))
      TestFp16Prefill(format, 4097, 257);
    if (format.type == gufo::core::GgmlType::kQ4_K ||
        format.type == gufo::core::GgmlType::kQ5_K) {
      TestFp16Prefill(format, 4096, 256);
    }
  }
  // Wide projections hold fragment-major tokens in registers
  // (HalfRegisterTokens); whole and ragged token tiles.
  TestFp16Prefill({gufo::core::GgmlType::kQ5_K, "Q5_K"}, 6144, 512);
  TestFp16Prefill({gufo::core::GgmlType::kIQ4_XS, "IQ4_XS"}, 6160, 257);
  TestFp16Prefill({gufo::core::GgmlType::kQ8_0, "Q8_0"}, 48, 129);
  TestFp16Prefill({gufo::core::GgmlType::kQ6_K, "Q6_K"}, 1057, 129);
  TestFp16Prefill({gufo::core::GgmlType::kIQ4_NL, "IQ4_NL"}, 48, 129);
  TestFp16Prefill({gufo::core::GgmlType::kIQ4_XS, "IQ4_XS"}, 1057, 129);
  // Attention K/V projections use the larger tile at long prefill widths.
  // An incomplete final token tile must preserve the same FP32 dot order.
  for (const auto& format : {FormatCase{gufo::core::GgmlType::kQ4_K, "Q4_K"},
                             FormatCase{gufo::core::GgmlType::kQ5_K, "Q5_K"},
                             FormatCase{gufo::core::GgmlType::kQ6_K, "Q6_K"},
                             FormatCase{gufo::core::GgmlType::kQ8_0, "Q8_0"}}) {
    TestFp16Prefill(format, 1024, 1025);
  }
  for (const auto& format : kFormats) {
    TestDecodeGemv(format);
  }
  for (const auto& format : kFormats) {
    TestPrefillGemm(format, 4);
    TestPrefillGemm(format, 128);
    // 128 is narrower and 288 wider than the 256-token macro tile the wide
    // route launches, so between them they cover a partially and a fully
    // populated token block plus a ragged tail.
    TestPrefillGemm(format, 288);
    if (format.type == gufo::core::GgmlType::kQ4_K ||
        format.type == gufo::core::GgmlType::kQ5_K ||
        format.type == gufo::core::GgmlType::kQ6_K ||
        format.type == gufo::core::GgmlType::kQ8_0) {
      // Native wave64: partial token tiles and a partial output-row tile.
      TestPrefillGemm(format, 129, 1057);
    }
    if (format.type == gufo::core::GgmlType::kIQ4_XS) {
      TestPrefillGemm(format, 129, 1024);
    }
  }
  for (const auto& format : kFormats) {
    if (format.type == gufo::core::GgmlType::kQ8_0) {
      continue;  // Q8_0's concurrent projection shapes are checked below.
    }
    for (const std::size_t batch :
         {std::size_t{1}, std::size_t{2}, std::size_t{3}, std::size_t{4},
          std::size_t{5}, std::size_t{6}, std::size_t{7}, std::size_t{8}}) {
      TestSmallBatchExactness(format, batch);
    }
  }
  TestRaggedFfnProjections();
  TestGroupedVerificationShapes();
  for (const auto rows : {17408U, 34816U})
    TestSmallBatchExactness(q4, 4, rows, 5120);
  TestSmallBatchExactness(q4, 4, 5120, 17408);
  TestSmallBatchExactness({gufo::core::GgmlType::kQ4_K, "Q4_K"}, 8, 1280, 5120);
  const FormatCase q8{gufo::core::GgmlType::kQ8_0, "Q8_0"};
  TestSmallBatchExactness(q8, 16, 34816, 5120);
  TestSmallBatchExactness(q8, 32, 10240, 5120);
  TestSmallBatchExactness(q8, 64, 5120, 17408);
  TestSmallBatchExactness(q8, 24, 34816, 5120);
  TestSmallBatchExactness(q8, 24, 10240, 5120);
  TestSmallBatchExactness(q8, 36, 5120, 17408);
  TestSmallBatchExactness(q8, 36, 5120, 6144);
  for (const auto batch : {17U, 23U, 25U, 31U, 33U, 35U}) {
    TestSmallBatchExactness(q8, batch, 34816, 5120);
    TestSmallBatchExactness(q8, batch, 5120, 17408);
  }
  TestSmallBatchExactness(q8, 19, 10240, 5120);
  TestSmallBatchExactness(q8, 28, 5120, 6144);
  // Production IQ4 verification shapes cover the two lane partials, grouped
  // requests and the longer down projection with independent token inputs.
  const FormatCase iq4{gufo::core::GgmlType::kIQ4_XS, "IQ4_XS"};
  TestSmallBatchExactness(iq4, 12, 34816, 5120);
  TestSmallBatchExactness(iq4, 28, 34816, 5120);
  TestSmallBatchExactness(iq4, 16, 5120, 17408);
  TestSmallBatchExactness(iq4, 42, 5120, 17408);
  using Type = gufo::core::GgmlType;
  // Q3_K and IQ4_NL FFNs share complete fourteen/sixteen-position groups,
  // including multiple requests and the last incomplete output-row tile.
  for (const auto& format :
       {FormatCase{Type::kQ3_K, "Q3_K"}, FormatCase{Type::kIQ4_NL, "IQ4_NL"}}) {
    for (const std::size_t batch : {14U, 32U, 42U, 64U})
      TestSmallBatchExactness(format, batch, 17408, 5120);
    // Verification widths (grouped four/eight-token tiles, ragged seven).
    TestSmallBatchExactness(format, 7, 5120, 17408);
    TestSmallBatchExactness(format, 8, 17408 + 5, 5120);
    TestSmallBatchExactness(format, 3, 40, 1280);
  }
  // Individual gate/up matrices keep fourteen-row blocks intact, including
  // three concurrent groups that previously needed a separate short tail.
  for (const auto& format : {FormatCase{Type::kQ4_K, "Q4_K"},
                             FormatCase{Type::kQ5_K, "Q5_K"}, iq4}) {
    TestSmallBatchExactness(format, 8, 34816, 5120);
    TestSmallBatchExactness(format, 8, 5120, 17408);
    TestSmallBatchExactness(format, 14, 17408, 5120);
    TestSmallBatchExactness(format, 42, 17408, 5120);
    TestPackedProjectionSwiGLU(format);
  }
  const std::pair<Type, Type> fused_formats[] = {
      {Type::kQ4_K, Type::kQ4_K},     {Type::kQ5_K, Type::kQ5_K},
      {Type::kIQ4_XS, Type::kIQ4_XS}, {Type::kQ4_K, Type::kQ5_K},
      {Type::kIQ4_XS, Type::kQ4_K},   {Type::kIQ4_XS, Type::kQ5_K},
      {Type::kQ4_K, Type::kIQ4_XS}};
  for (const auto& [gate, up] : fused_formats) {
    TestFusedSwiGLU(gate, up, 66, 768);
    if (gate != up) {
      // Different byte strides, full tiles, and both row and token tails
      // (fragment-major outputs keep whole 16-row operands).
      TestFp16MixedPair(gate, up, 256, 256);
      TestFp16MixedPair(gate, up, 272, 259);
    }
  }
  // Additional FP16 pairs cover the remaining FFN layers in this checkpoint.
  // Keep complete tiles and independently ragged row/token tails.
  for (const auto& [gate, up] : {std::pair{Type::kQ6_K, Type::kQ5_K},
                                 std::pair{Type::kIQ4_XS, Type::kQ3_K},
                                 std::pair{Type::kQ3_K, Type::kIQ4_XS},
                                 std::pair{Type::kIQ4_NL, Type::kIQ4_XS},
                                 std::pair{Type::kIQ4_NL, Type::kQ5_K},
                                 std::pair{Type::kQ5_K, Type::kIQ4_NL}}) {
    TestFp16MixedPair(gate, up, 256, 256);
    TestFp16MixedPair(gate, up, 272, 259);
  }
  TestFusedSwiGLU(Type::kQ4_K, Type::kQ5_K, 65, 768);
  TestFusedSwiGLU(Type::kQ8_0, Type::kQ8_0, 17408, 5120);
  TestFusedSwiGLU(Type::kQ6_K, Type::kQ6_K, 17408, 5120);
  if (g_failed) {
    std::cerr << "q4kxl quant equivalence FAILED\n";
    return 1;
  }
  std::cout << "q4kxl quant equivalence passed\n";
  return 0;
}

#else
int main() {
  return 0;
}
#endif
