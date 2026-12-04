#include "src/models/qwen4exp/host_reencode.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

#include "src/core/quant/ggml_dequant.hpp"

namespace gufo::models::qwen4exp {

std::uint16_t FloatToFp16Bits(float value) noexcept {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const std::uint32_t sign = (bits >> 16) & 0x8000U;
  const std::uint32_t magnitude = bits & 0x7FFFFFFFU;
  if (magnitude >= 0x7F800000U)  // inf, NaN
    return static_cast<std::uint16_t>(sign | 0x7C00U |
                                      (magnitude > 0x7F800000U ? 0x200U : 0U));
  if (magnitude >= 0x477FF000U)  // rounds to or above 65520: infinity
    return static_cast<std::uint16_t>(sign | 0x7C00U);
  if (magnitude < 0x33000001U)  // at most half the smallest subnormal
    return static_cast<std::uint16_t>(sign);
  std::uint32_t exponent = magnitude >> 23;
  std::uint32_t mantissa = (magnitude & 0x7FFFFFU) | 0x800000U;
  std::uint32_t half;
  if (exponent < 113) {                          // subnormal half
    const std::uint32_t shift = 126 - exponent;  // 14..24
    half = mantissa >> shift;
    const std::uint32_t rest = mantissa & ((1U << shift) - 1);
    const std::uint32_t mid = 1U << (shift - 1);
    if (rest > mid || (rest == mid && (half & 1U)))
      ++half;
  } else {
    half = ((exponent - 112) << 10) | ((mantissa >> 13) & 0x3FFU);
    const std::uint32_t rest = mantissa & 0x1FFFU;
    if (rest > 0x1000U || (rest == 0x1000U && (half & 1U)))
      ++half;  // may carry into the exponent, which is the right rounding
  }
  return static_cast<std::uint16_t>(sign | half);
}

namespace {

void EncodeRows(core::GgmlType type, const std::uint8_t* src,
                std::size_t src_row_bytes, std::size_t first, std::size_t last,
                std::size_t cols, std::uint8_t* dst) {
  const std::size_t blocks = cols / kQ8_0BlockElements;
  std::vector<float> values(type == core::GgmlType::kIQ4_NL ? 0 : cols);
  for (std::size_t r = first; r < last; ++r) {
    const std::uint8_t* in = src + r * src_row_bytes;
    std::uint8_t* out = dst + (r - first) * blocks * kQ8_0BlockBytes;
    if (type == core::GgmlType::kIQ4_NL) {
      // 18-byte block: F16 scale, then 16 bytes of nibble pairs holding
      // elements j (low) and j + 16 (high).
      for (std::size_t b = 0; b < blocks; ++b) {
        const std::uint8_t* q = in + b * 18;
        std::uint8_t* o = out + b * kQ8_0BlockBytes;
        std::memcpy(o, q, 2);
        auto* qs = reinterpret_cast<std::int8_t*>(o + 2);
        for (std::size_t j = 0; j < 16; ++j) {
          qs[j] = quant::kValuesIq4Nl[q[2 + j] & 0x0F];
          qs[j + 16] = quant::kValuesIq4Nl[q[2 + j] >> 4];
        }
      }
      continue;
    }
    if (type == core::GgmlType::kQ5_K)
      quant::DequantizeQ5_K(in, values.data(), cols);
    else
      quant::DequantizeQ6_K(in, values.data(), cols);
    for (std::size_t b = 0; b < blocks; ++b) {
      const float* x = values.data() + b * kQ8_0BlockElements;
      float amax = 0.0F;
      for (std::size_t j = 0; j < kQ8_0BlockElements; ++j)
        amax = std::max(amax, std::fabs(x[j]));
      std::uint16_t scale_bits = FloatToFp16Bits(amax / 127.0F);
      float scale = quant::Fp16ToFloat(scale_bits);
      // Subnormal scales are coarse: step up until no code needs clamping.
      while (amax > 127.5F * scale && scale_bits < 0x7BFF)
        scale = quant::Fp16ToFloat(++scale_bits);
      const float inverse = scale != 0.0F ? 1.0F / scale : 0.0F;
      std::uint8_t* o = out + b * kQ8_0BlockBytes;
      std::memcpy(o, &scale_bits, 2);
      auto* qs = reinterpret_cast<std::int8_t*>(o + 2);
      for (std::size_t j = 0; j < kQ8_0BlockElements; ++j) {
        const float q = std::nearbyint(x[j] * inverse);
        qs[j] = static_cast<std::int8_t>(std::clamp(q, -127.0F, 127.0F));
      }
    }
  }
}

}  // namespace

std::size_t UploadedRowBytes(core::GgmlType type, std::size_t cols) noexcept {
  switch (type) {
    case core::GgmlType::kF32:
      return cols * 4;
    case core::GgmlType::kF16:
    case core::GgmlType::kBF16:
      return cols * 2;
    default:
      return quant::QuantizedRowBytes(type, cols);
  }
}

void EncodeRowsQ8_0(core::GgmlType type, const std::uint8_t* src,
                    std::size_t src_row_bytes, std::size_t rows,
                    std::size_t cols, std::uint8_t* dst) {
  EncodeRows(type, src, src_row_bytes, 0, rows, cols, dst);
}

void EncodeRowsQ8_0Parallel(core::GgmlType type, const std::uint8_t* src,
                            std::size_t src_row_bytes, std::size_t rows,
                            std::size_t cols, std::uint8_t* dst,
                            std::size_t workers) {
  workers = std::clamp<std::size_t>(workers, 1, std::max<std::size_t>(rows, 1));
  const std::size_t chunk = (rows + workers - 1) / workers;
  const std::size_t row_bytes = Q8_0Bytes(1, cols);
  // jthread joins on destruction, so a failed thread start (an exception
  // from the constructor) still joins the threads already running.
  std::vector<std::jthread> threads;
  threads.reserve(workers);
  for (std::size_t first = chunk; first < rows; first += chunk) {
    const std::size_t last = std::min(rows, first + chunk);
    threads.emplace_back([=] {
      EncodeRows(type, src + first * src_row_bytes, src_row_bytes, 0,
                 last - first, cols, dst + first * row_bytes);
    });
  }
  EncodeRows(type, src, src_row_bytes, 0, std::min(rows, chunk), cols, dst);
}

void DecodeRowsF32(core::GgmlType type, const std::uint8_t* src,
                   std::size_t src_row_bytes, std::size_t rows,
                   std::size_t cols, float* dst) {
  for (std::size_t r = 0; r < rows; ++r) {
    const std::uint8_t* in = src + r * src_row_bytes;
    float* out = dst + r * cols;
    switch (type) {
      case core::GgmlType::kQ8_0:
        quant::DequantizeQ8_0(in, out, cols);
        break;
      case core::GgmlType::kQ5_K:
        quant::DequantizeQ5_K(in, out, cols);
        break;
      case core::GgmlType::kQ6_K:
        quant::DequantizeQ6_K(in, out, cols);
        break;
      case core::GgmlType::kBF16:
        for (std::size_t i = 0; i < cols; ++i) {
          std::uint16_t h = 0;
          std::memcpy(&h, in + 2 * i, 2);
          const std::uint32_t bits = static_cast<std::uint32_t>(h) << 16;
          std::memcpy(out + i, &bits, 4);
        }
        break;
      case core::GgmlType::kF16:
        for (std::size_t i = 0; i < cols; ++i) {
          std::uint16_t h = 0;
          std::memcpy(&h, in + 2 * i, 2);
          out[i] = quant::Fp16ToFloat(h);
        }
        break;
      default:
        std::fill_n(out, cols, 0.0F);  // CanDecodeF32 excludes this
        break;
    }
  }
}

}  // namespace gufo::models::qwen4exp
